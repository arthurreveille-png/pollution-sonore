"""Ré-entraînement de YAMNet modifié, sur EXACTEMENT les mêmes clips et le même découpage que le CNN.

    python -m src.yamnet.entrainer --audio data/prepare/yamnet_audio_16k.npz

1. Spectrogrammes du frontal modifié (50-7 800 Hz, 64 ms, 2 s) calculés une fois, gardés en mémoire.
2. Phase 1 (3 époques, pas 1e-3) : convolutions figées sur les poids de Google ; seules la nouvelle
   sortie (10 classes) et les BatchNorm s'adaptent à la nouvelle entrée.
3. Phase 2 (jusqu'à 40 époques, pas 1e-4) : tout le réseau est ré-entraîné ; arrêt anticipé sur
   val_loss (patience 6, pas avant l'époque 5) ; pas divisé par 2 après 3 époques sans progrès.
4. Évaluation sur le test, avec les mêmes sorties que le CNN (comparaison directe) :
   runs/yamnet/<date>/ : modele.ckpt, resultats.json, confusion.csv, predictions_test.csv,
   journal_phase1.csv, journal_phase2.csv, config.json.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from src.cnn.config import CLASSES
from src.cnn.evaluer import origine, rapport
from . import frontal as F
from .modele import YAMNetModifie

URL_POIDS = 'https://storage.googleapis.com/audioset/yamnet.h5'
MASQUE_TEMPS_MAX = round(30 * F.N_TRAMES / 216)      # même proportion que le CNN (~14 % de la durée)
MASQUE_FREQ_MAX = 10


class ArretAnticipe(EarlyStopping):
    """Arrêt anticipé qui ne commence à surveiller qu'à partir de l'époque `debut` (les premières
    époques de la phase 2 sont instables, le temps que les BatchNorm se recalent)."""

    def __init__(self, debut: int, **kw):
        super().__init__(**kw)
        self.debut = debut

    def _run_early_stopping_check(self, trainer):
        if trainer.current_epoch >= self.debut:
            super()._run_early_stopping_check(trainer)


class Spectros(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor, augmenter: bool):
        self.X, self.y, self.augmenter = X, y, augmenter

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].clone()
        if self.augmenter:                     # SpecAugment : blocs mis à la valeur minimale du clip
            bas = x.min()
            t = int(torch.randint(0, MASQUE_TEMPS_MAX, ()))
            t0 = int(torch.randint(0, max(1, x.shape[0] - t), ()))
            x[t0:t0 + t] = bas
            f = int(torch.randint(0, MASQUE_FREQ_MAX, ()))
            f0 = int(torch.randint(0, max(1, x.shape[1] - f), ()))
            x[:, f0:f0 + f] = bas
        return x, self.y[i]


class ModuleYAMNet(pl.LightningModule):
    def __init__(self, lr: float = 1e-4, poids_classes=None, reduire_lr: bool = True):
        super().__init__()
        self.save_hyperparameters(ignore=['poids_classes'])
        self.net = YAMNetModifie(n_classes=len(CLASSES))
        self.critere = nn.CrossEntropyLoss(weight=poids_classes if poids_classes is not None
                                           else torch.ones(len(CLASSES)))

    def forward(self, x):
        return self.net(x)

    def _etape(self, lot, nom):
        x, y = lot
        z = self(x)
        perte = self.critere(z, y)
        self.log(f'{nom}_loss', perte, on_epoch=True, on_step=False, prog_bar=True)
        self.log(f'{nom}_acc', (z.argmax(1) == y).float().mean(), on_epoch=True, on_step=False, prog_bar=True)
        return perte

    def training_step(self, lot, _):
        return self._etape(lot, 'train')

    def validation_step(self, lot, _):
        return self._etape(lot, 'val')

    def configure_optimizers(self):
        opt = torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=self.hparams.lr)
        if not self.hparams.reduire_lr:
            return opt
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=3)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'monitor': 'val_loss'}}


def charger_audio(npz: Path):
    z = np.load(npz)
    m = pd.read_csv(io.StringIO(str(z['manifest'])))
    assert int(z['sr']) == F.SR and z['audio'].shape[1] == F.N_ECH, 'audio inattendu (16 kHz, 2 s attendus)'
    return z['audio'], m


@torch.no_grad()
def spectrogrammes(audio_int16: np.ndarray, device) -> torch.Tensor:
    fr = F.Frontal().to(device)
    out = []
    for i in range(0, len(audio_int16), 512):
        y = torch.from_numpy(audio_int16[i:i + 512].astype(np.float32) / 32767).to(device)
        out.append(fr(y).cpu())
    return torch.cat(out)                                         # (N, 194, 64)


def poids_classes(y_train: np.ndarray) -> torch.Tensor:
    n = np.bincount(y_train, minlength=len(CLASSES)).astype(float)
    w = np.where(n > 0, 1.0 / np.maximum(n, 1), 0.0)
    return torch.tensor(w / w[n > 0].mean(), dtype=torch.float32)


def obtenir_poids_google(chemin: Path) -> Path:
    if not chemin.exists():
        from src.donnees.telecharger import telecharger
        telecharger(URL_POIDS, chemin)
    return chemin


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--audio', type=Path, required=True, help='sortie de src.yamnet.preparer_audio')
    a.add_argument('--poids', type=Path, default=Path('data/poids/yamnet.h5'),
                   help='poids de Google (téléchargés automatiquement s\'ils manquent)')
    a.add_argument('--runs', type=Path, default=Path('runs/yamnet'))
    a.add_argument('--epochs-tete', type=int, default=3)
    a.add_argument('--epochs', type=int, default=40)
    a.add_argument('--batch', type=int, default=64)
    a.add_argument('--seed', type=int, default=42)
    args = a.parse_args(argv)

    pl.seed_everything(args.seed, workers=True)
    run = args.runs / datetime.now().strftime('%Y-%m-%d_%H%M%S')
    run.mkdir(parents=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Calcul sur :', torch.cuda.get_device_name(0) if device == 'cuda' else 'processeur')

    # 1. Données : mêmes clips, même découpage que le CNN
    audio, m = charger_audio(args.audio)
    m['label_idx'] = m['label'].map({c: i for i, c in enumerate(CLASSES)})
    X = spectrogrammes(audio, device)
    y = torch.tensor(m['label_idx'].values)
    idx = {s: np.where(m['split'] == s)[0] for s in ('train', 'val', 'test')}
    print('Clips :', {s: len(v) for s, v in idx.items()}, '| spectrogrammes', tuple(X.shape[1:]))

    def loader(s, aug):
        return DataLoader(Spectros(X[idx[s]], y[idx[s]], aug), batch_size=args.batch, shuffle=aug)

    w = poids_classes(m['label_idx'].values[idx['train']])
    json.dump({'frontal': {k: getattr(F, k) for k in ('SR', 'FENETRE', 'PAS', 'N_MELS', 'FMIN', 'FMAX', 'LOG_OFFSET', 'N_ECH', 'N_TRAMES')},
               'epochs_tete': args.epochs_tete, 'epochs': args.epochs, 'batch': args.batch, 'seed': args.seed,
               'audio': str(args.audio), 'poids_google': str(args.poids)}, open(run / 'config.json', 'w'), indent=2)

    # 2. Phase 1 : convolutions figées, sortie + BatchNorm s'adaptent
    module = ModuleYAMNet(lr=1e-3, poids_classes=w, reduire_lr=False)
    module.net.charger_poids_google(obtenir_poids_google(args.poids))
    for nom, p in module.net.named_parameters():
        p.requires_grad = not ('.conv.' in nom or '.dw.' in nom or '.pw.' in nom)
    t1 = pl.Trainer(max_epochs=args.epochs_tete, accelerator='auto', default_root_dir=run,
                    logger=CSVLogger(run, name='phase1', version=''), enable_checkpointing=False)
    t1.fit(module, loader('train', True), loader('val', False))

    # 3. Phase 2 : tout le réseau
    for p in module.net.parameters():
        p.requires_grad = True
    module.hparams.lr, module.hparams.reduire_lr = 1e-4, True
    ckpt = ModelCheckpoint(dirpath=run, filename='modele', monitor='val_loss', mode='min',
                           save_top_k=1, enable_version_counter=False)
    t2 = pl.Trainer(max_epochs=args.epochs, accelerator='auto', default_root_dir=run,
                    logger=CSVLogger(run, name='phase2', version=''),
                    callbacks=[ArretAnticipe(5, monitor='val_loss', patience=6, mode='min'),
                               ckpt, LearningRateMonitor('epoch')])
    t2.fit(module, loader('train', True), loader('val', False))

    # 4. Évaluation du meilleur modèle sur le test
    meilleur = ModuleYAMNet.load_from_checkpoint(ckpt.best_model_path, poids_classes=w, strict=True).cpu().eval()
    with torch.no_grad():
        p = torch.cat([torch.softmax(meilleur(xb), 1) for xb, _ in loader('test', False)]).numpy()
    t = m.iloc[idx['test']].reset_index(drop=True).copy()
    t['pred'] = [CLASSES[k] for k in p.argmax(1)]
    t['proba_pred'] = p.max(1).round(4)
    t['proba_vraie'] = p[np.arange(len(t)), t['label_idx']].round(4)
    t['origine'] = [origine(a, b, c) for a, b, c in zip(t['path'], t['source'], t['label'])]
    t['micro_idmt'] = t['path'].str.extract(r'_(ME|SE)_CH\d+')[0]
    for i, c in enumerate(CLASSES):
        t[f'p_{c}'] = p[:, i].round(4)
    t.to_csv(run / 'predictions_test.csv', index=False)

    presents = [c for c in CLASSES if (t['label'] == c).any() or (t['pred'] == c).any()]
    rap = classification_report(t['label'], t['pred'], labels=presents, digits=3, output_dict=True, zero_division=0)
    json.dump({'exactitude_test': float((t['label'] == t['pred']).mean()),
               'f1_macro_test': float(f1_score(t['label'], t['pred'], labels=presents, average='macro', zero_division=0)),
               'meilleure_val_loss': float(ckpt.best_model_score),
               'epochs_phase2': int(t2.current_epoch),
               'rapport_par_classe': rap}, open(run / 'resultats.json', 'w'), indent=2)
    pd.DataFrame(confusion_matrix(t['label'], t['pred'], labels=presents),
                 index=[f'vrai_{c}' for c in presents], columns=presents).to_csv(run / 'confusion.csv')
    for ph in ('phase1', 'phase2'):
        if (run / ph / 'metrics.csv').exists():
            shutil.move(str(run / ph / 'metrics.csv'), str(run / f'journal_{ph}.csv'))
            shutil.rmtree(run / ph, ignore_errors=True)

    print(classification_report(t['label'], t['pred'], labels=presents, digits=3, zero_division=0))
    rapport(t)
    print(f'\nModèle et résultats : {run}')


if __name__ == '__main__':
    main()
