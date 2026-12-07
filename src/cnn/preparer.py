"""Préparation des données du CNN corrigé.

    python -m src.cnn.preparer --donnees data/brut --sortie data/prepare/cnn

1. Inventaire des bases, avec l'enregistrement d'origine de chaque fichier.
2. Plafond de 1 000 clips par classe, réparti entre les bases (inchangé).
3. Les 2 s les plus fortes de chaque clip -> log-mel (64 x 87), sans silence ajouté (B4).
4. Découpage 70/15/15 PAR ENREGISTREMENT, stratifié par classe et par base (A1 à A4).
5. Moyenne et écart-type PAR BANDE DE FRÉQUENCE, sur l'entraînement seulement (C1).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import audio, config as C
from .sources import inventaire


def plafonner(df: pd.DataFrame, plafond: int, seed: int) -> pd.DataFrame:
    """Au plus `plafond` clips par classe, au prorata de chaque base (logique de l'ancien NB 02)."""
    rng, morceaux = np.random.default_rng(seed), []
    for _, g in df.groupby('label'):
        if len(g) <= plafond:
            morceaux.append(g)
            continue
        quota = (g['source'].value_counts() / len(g) * plafond).round().astype(int)
        quota.iloc[0] += plafond - quota.sum()
        for src, n in quota.items():
            s = g[g['source'] == src]
            morceaux.append(s.iloc[rng.choice(len(s), size=min(n, len(s)), replace=False)])
    return pd.concat(morceaux).sort_index()


def decouper(df: pd.DataFrame, seed: int) -> pd.Series:
    """70/15/15 par enregistrement (`groupe`), stratifié par classe + base.

    20 plis groupés : 3 pour le test (15 %), 3 pour la validation (15 %), 14 pour l'entraînement."""
    pli = np.empty(len(df), int)
    strate = df['label'] + '_' + df['source']
    for k, (_, idx) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=seed)
                                 .split(df, strate, df['groupe'])):
        pli[idx] = k
    n_test, n_val = round(20 * C.PART_TEST), round(20 * C.PART_VAL)
    return pd.Series(np.where(pli < n_test, 'test', np.where(pli < n_test + n_val, 'val', 'train')),
                     index=df.index)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--donnees', type=Path, required=True, help='dossier contenant IDMT_Traffic, MELAUDIS_*, us8k_filtered')
    a.add_argument('--sortie', type=Path, required=True)
    a.add_argument('--seed', type=int, default=C.SEED)
    args = a.parse_args(argv)
    sortie = args.sortie
    (sortie / 'logmel').mkdir(parents=True, exist_ok=True)

    # 1. Inventaire
    tout, ecarts = inventaire(args.donnees)
    print(f'Inventaire : {len(tout)} fichiers')
    print(pd.crosstab(tout['label'], tout['source']))

    # 2. Plafond
    df = plafonner(tout, C.PLAFOND_PAR_CLASSE, args.seed).reset_index(drop=True)
    print(f'\nAprès plafond de {C.PLAFOND_PAR_CLASSE} par classe : {len(df)} clips')

    # 3. Caractéristiques
    chemins, niveaux, garde = [], [], np.zeros(len(df), bool)
    for i, row in df.iterrows():
        try:
            y = audio.fenetre_la_plus_forte(audio.charger(row['path']))
        except Exception as e:                            # fichier illisible : compté, pas ignoré en silence
            ecarts[f'illisible ({type(e).__name__})'] += 1
            chemins.append(''); niveaux.append(np.nan)
            continue
        if y is None:
            ecarts[f'{row["source"]} : plus court que {C.DUREE_S} s (écarté)'] += 1
            chemins.append(''); niveaux.append(np.nan)
            continue
        f = sortie / 'logmel' / f'{i:06d}.npy'
        np.save(f, audio.logmel(y))
        chemins.append(f'logmel/{f.name}'); niveaux.append(audio.niveau_dbfs(y)); garde[i] = True
        if (i + 1) % 500 == 0:
            print(f'  caractéristiques : {i + 1}/{len(df)}', flush=True)
    df['logmel'], df['niveau_dbfs'] = chemins, niveaux
    df = df[garde].reset_index(drop=True)
    df['label_idx'] = df['label'].map(C.CLASS2IDX)

    # 4. Découpage par enregistrement
    df['split'] = decouper(df, args.seed)
    g = {s: set(df.loc[df.split == s, 'groupe']) for s in ('train', 'val', 'test')}
    assert not (g['train'] & g['val'] or g['train'] & g['test'] or g['val'] & g['test']), 'fuite entre parties'
    print('\nDécoupage (clips) :')
    print(pd.crosstab(df['label'], df['split'])[['train', 'val', 'test']])

    # 5. Normalisation par bande, sur l'entraînement
    somme, somme2, n = np.zeros(C.N_MELS), np.zeros(C.N_MELS), 0
    for f in df.loc[df.split == 'train', 'logmel']:
        x = np.load(sortie / f).astype(np.float64)
        somme += x.sum(1); somme2 += (x ** 2).sum(1); n += x.shape[1]
    moy = somme / n
    ecart = np.sqrt(np.maximum(somme2 / n - moy ** 2, 0))
    np.savez(sortie / 'normalisation.npz', moyenne=moy.astype(np.float32), ecart_type=ecart.astype(np.float32))

    df.to_csv(sortie / 'manifest.csv', index=False)
    rapport = {
        'fichiers_inventories': int(len(tout)),
        'clips_retenus': int(len(df)),
        'ecarts': dict(ecarts),
        'par_classe_et_partie': pd.crosstab(df['label'], df['split']).to_dict(),
        'par_classe_et_base': pd.crosstab(df['label'], df['source']).to_dict(),
        'enregistrements_par_partie': {s: len(v) for s, v in g.items()},
    }
    json.dump(rapport, open(sortie / 'rapport_preparation.json', 'w'), indent=2, ensure_ascii=False)
    print('\nÉcarts :', dict(ecarts))
    print(f'Sorties dans {sortie}')


if __name__ == '__main__':
    main()
