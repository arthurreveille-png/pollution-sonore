"""Entraînement et évaluation du CNN corrigé.

    python -m src.cnn.entrainer --prep data/prepare/cnn --runs runs/cnn

Chaque exécution écrit dans son propre dossier runs/cnn/AAAA-MM-JJ_HHMMSS/ (D2, D3) :
    modele.ckpt           meilleur modèle selon val_loss (D1)
    normalisation.npz     statistiques à utiliser avec CE modèle
    journal.csv           journal de CETTE exécution
    resultats.json        exactitude, F1 macro, rapport par classe sur le test
    confusion.csv         matrice de confusion du test
    predictions_test.csv  prédictions clip par clip (analyse : python -m src.cnn.evaluer)
    config.json           paramètres utilisés
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from . import config as C
from .modele import AudioClassifier, SpectroDataset


def jeux(prep: Path, manifest: pd.DataFrame, norm, workers: int):
    def charge(split, augmenter):
        d = manifest[manifest.split == split]
        ds = SpectroDataset([prep / f for f in d['logmel']], d['label_idx'],
                            norm['moyenne'], norm['ecart_type'], augmenter)
        # persistent_workers : sous Windows, évite de relancer les processus de chargement à chaque époque
        return DataLoader(ds, batch_size=C.BATCH, shuffle=augmenter, num_workers=workers,
                          persistent_workers=workers > 0)
    return charge('train', True), charge('val', False), charge('test', False)


def poids(manifest):
    """Poids inverses des fréquences, moyenne 1 (inchangé) ; 0 pour une classe absente."""
    n = np.bincount(manifest.loc[manifest.split == 'train', 'label_idx'], minlength=len(C.CLASSES)).astype(float)
    w = np.where(n > 0, 1.0 / np.maximum(n, 1), 0.0)
    return torch.tensor(w / w[n > 0].mean(), dtype=torch.float32)


@torch.no_grad()
def predire(module, loader):
    module.eval()
    vrais, preds = [], []
    for x, y in loader:
        preds.append(module(x).argmax(1).numpy()); vrais.append(y.numpy())
    return np.concatenate(vrais), np.concatenate(preds)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--prep', type=Path, required=True, help='sortie de src.cnn.preparer')
    a.add_argument('--runs', type=Path, default=Path('runs/cnn'))
    a.add_argument('--epochs', type=int, default=C.MAX_EPOCHS)
    a.add_argument('--workers', type=int, default=0)
    a.add_argument('--seed', type=int, default=C.SEED)
    args = a.parse_args(argv)

    pl.seed_everything(args.seed, workers=True)
    run = args.runs / datetime.now().strftime('%Y-%m-%d_%H%M%S')          # D2 : un dossier par exécution
    run.mkdir(parents=True)
    manifest = pd.read_csv(args.prep / 'manifest.csv')
    norm = np.load(args.prep / 'normalisation.npz')
    shutil.copy(args.prep / 'normalisation.npz', run / 'normalisation.npz')
    json.dump({k: v for k, v in vars(C).items() if k.isupper()} | {'prep': str(args.prep), 'epochs': args.epochs},
              open(run / 'config.json', 'w'), indent=2, default=str)

    train, val, test = jeux(args.prep, manifest, norm, args.workers)
    w = poids(manifest)
    print('Poids des classes :', dict(zip(C.CLASSES, w.numpy().round(3))))
    module = AudioClassifier(poids_classes=w)

    ckpt = ModelCheckpoint(dirpath=run, filename='modele', monitor='val_loss', mode='min',   # D1
                           save_top_k=1, enable_version_counter=False)
    trainer = pl.Trainer(
        # 'warn' et non True : AdaptiveAvgPool2d n'a pas de version déterministe sur GPU
        max_epochs=args.epochs, accelerator='auto', deterministic='warn', default_root_dir=run,
        logger=CSVLogger(run, name='', version=''),                                       # D3
        callbacks=[EarlyStopping(monitor='val_loss', patience=C.PATIENCE_ARRET, mode='min'),
                   ckpt, LearningRateMonitor('epoch')])
    trainer.fit(module, train, val)

    meilleur = AudioClassifier.load_from_checkpoint(ckpt.best_model_path, poids_classes=w, strict=True)  # E5
    vrais, preds = predire(meilleur.cpu(), test)
    presents = sorted(set(vrais) | set(preds))
    noms = [C.CLASSES[i] for i in presents]
    rapport = classification_report(vrais, preds, labels=presents, target_names=noms, digits=3,
                                    output_dict=True, zero_division=0)
    resultats = {
        'exactitude_test': float(np.mean(vrais == preds)),
        'f1_macro_test': float(f1_score(vrais, preds, labels=presents, average='macro', zero_division=0)),
        'meilleure_val_loss': float(ckpt.best_model_score),
        'epochs_effectuees': int(trainer.current_epoch),
        'rapport_par_classe': rapport,
    }
    json.dump(resultats, open(run / 'resultats.json', 'w'), indent=2)
    pd.DataFrame(confusion_matrix(vrais, preds, labels=presents),
                 index=[f'vrai_{c}' for c in noms], columns=noms).to_csv(run / 'confusion.csv')
    if (run / 'metrics.csv').exists():
        (run / 'metrics.csv').rename(run / 'journal.csv')

    from .evaluer import predire as predictions_detaillees
    predictions_detaillees(run, args.prep, 'test').drop(columns=['logmel']).to_csv(run / 'predictions_test.csv', index=False)

    print(classification_report(vrais, preds, labels=presents, target_names=noms, digits=3, zero_division=0))
    print(f"Exactitude test : {resultats['exactitude_test']:.1%} | F1 macro : {resultats['f1_macro_test']:.3f}")
    print(f'Modèle et résultats : {run}')


if __name__ == '__main__':
    main()
