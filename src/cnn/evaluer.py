"""Évaluation détaillée d'un CNN déjà entraîné : prédictions clip par clip et erreurs par origine.

    python -m src.cnn.evaluer runs/cnn/<exécution> --prep data/prepare/cnn [--partie test]

Écrit dans le dossier de l'exécution :
    predictions_<partie>.csv   une ligne par clip : origine, vraie classe, classe prédite, probabilités
et affiche :
    - le rappel par classe et par origine (IDMT / Melaudis / UrbanSound8K ; passage, fond, ralenti) ;
    - pour le fond sonore, ce que chaque origine est prise pour ;
    - pour IDMT, l'écart entre micro de mesure (SE) et micro MEMS (ME), proche d'un capteur bon marché ;
    - les confusions les plus fréquentes, détaillées par origine.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from . import config as C
from .modele import AudioClassifier, SpectroDataset


def origine(path: str, source: str, label: str) -> str:
    """Origine fine d'un clip, pour savoir d'où viennent les erreurs."""
    if source == 'MelVeh':
        return 'Melaudis ralenti' if 'Idling' in path else 'Melaudis passage'
    if source == 'MelBG':
        return 'Melaudis fond'
    if source == 'IDMT':
        return 'IDMT fond' if label == 'BG' else 'IDMT passage'
    return 'UrbanSound8K'


@torch.no_grad()
def predire(run: Path, prep: Path, partie: str = 'test', workers: int = 0) -> pd.DataFrame:
    m = pd.read_csv(prep / 'manifest.csv')
    m = m[m['split'] == partie].reset_index(drop=True)
    norm = np.load(run / 'normalisation.npz')
    module = AudioClassifier.load_from_checkpoint(run / 'modele.ckpt', map_location='cpu', strict=True)
    module.eval()
    ds = SpectroDataset([prep / f for f in m['logmel']], m['label_idx'], norm['moyenne'], norm['ecart_type'])
    probas = []
    for x, _ in DataLoader(ds, batch_size=256, num_workers=workers):
        probas.append(torch.softmax(module(x), 1).numpy())
    p = np.concatenate(probas)
    m['pred'] = [C.CLASSES[k] for k in p.argmax(1)]
    m['proba_pred'] = p.max(1).round(4)
    m['proba_vraie'] = p[np.arange(len(m)), m['label_idx']].round(4)
    m['origine'] = [origine(a, b, c) for a, b, c in zip(m['path'], m['source'], m['label'])]
    m['micro_idmt'] = m['path'].str.extract(r'_(ME|SE)_CH\d+')[0]
    for i, c in enumerate(C.CLASSES):
        m[f'p_{c}'] = p[:, i].round(4)
    return m


def rapport(m: pd.DataFrame):
    pd.set_option('display.width', 200)
    juste = m['label'] == m['pred']
    print(f"Exactitude : {juste.mean():.1%} | F1 macro : "
          f"{f1_score(m['label'], m['pred'], average='macro'):.3f} | {len(m)} clips\n")

    print('=== Rappel par classe et par origine (nombre de clips entre parenthèses) ===')
    t = m.assign(juste=juste).groupby(['label', 'origine'])['juste'].agg(['mean', 'size'])
    print(t.apply(lambda r: f"{r['mean']:.0%} ({int(r['size'])})", axis=1).unstack(fill_value='').to_string())

    print('\n=== Fond sonore : ce que chaque origine est prise pour (en %) ===')
    bg = m[m['label'] == 'BG']
    print((pd.crosstab(bg['origine'], bg['pred'], normalize='index') * 100).round(0).astype(int).to_string())

    idmt = m[m['source'] == 'IDMT']
    if len(idmt):
        print('\n=== IDMT : micro de mesure (SE) contre micro MEMS (ME), rappel par classe ===')
        print(idmt.assign(juste=juste[idmt.index]).groupby(['label', 'micro_idmt'])['juste']
              .mean().unstack().map('{:.0%}'.format).to_string())

    print('\n=== Confusions les plus fréquentes, par origine ===')
    err = m[~juste]
    top = err.groupby(['label', 'pred']).size().sort_values(ascending=False).head(10)
    for (vrai, pred), n in top.items():
        detail = err[(err['label'] == vrai) & (err['pred'] == pred)]['origine'].value_counts()
        print(f'  {vrai:>12} -> {pred:<12} {n:>3}   ' + ', '.join(f'{o} : {k}' for o, k in detail.items()))

    print('\n=== Confiance du modèle ===')
    print(f"  Prédictions justes : proba médiane {m.loc[juste, 'proba_pred'].median():.2f}")
    print(f"  Prédictions fausses : proba médiane {m.loc[~juste, 'proba_pred'].median():.2f}")


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('run', type=Path, help="dossier d'une exécution de src.cnn.entrainer")
    a.add_argument('--prep', type=Path, required=True, help='sortie de src.cnn.preparer')
    a.add_argument('--partie', default='test', choices=['train', 'val', 'test'])
    args = a.parse_args(argv)
    m = predire(args.run, args.prep, args.partie)
    sortie = args.run / f'predictions_{args.partie}.csv'
    m.drop(columns=['logmel']).to_csv(sortie, index=False)
    rapport(m)
    print(f'\nPrédictions clip par clip : {sortie}')


if __name__ == '__main__':
    main()
