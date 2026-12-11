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


def _un_decoupage(df: pd.DataFrame, seed: int) -> np.ndarray:
    """70/15/15 par enregistrement (`groupe`), stratifié par classe + base : 20 plis groupés,
    3 pour le test, 3 pour la validation, 14 pour l'entraînement."""
    pli = np.empty(len(df), int)
    strate = df['label'] + '_' + df['source']
    for k, (_, idx) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=seed)
                                 .split(df, strate, df['groupe'])):
        pli[idx] = k
    n_test, n_val = round(20 * C.PART_TEST), round(20 * C.PART_VAL)
    return np.where(pli < n_test, 'test', np.where(pli < n_test + n_val, 'val', 'train'))


def ecart_cible(df: pd.DataFrame, split: np.ndarray) -> float:
    """Plus grand écart, toutes classes confondues, entre la part réelle de val ou de test et 15 %."""
    t = pd.crosstab(df['label'], split, normalize='index').reindex(columns=['val', 'test'], fill_value=0)
    return float(max((t['val'] - C.PART_VAL).abs().max(), (t['test'] - C.PART_TEST).abs().max()))


def decouper(df: pd.DataFrame, seed: int, essais: int = 200) -> pd.Series:
    """Le meilleur de `essais` découpages par enregistrement : celui dont la classe la plus déséquilibrée
    s'écarte le moins de 70/15/15. Les enregistrements de UrbanSound8K fournissent souvent plusieurs
    extraits, ce qui rend un tirage unique très inégal pour les petites classes (klaxon : 6 % en test)."""
    meilleur, score = None, np.inf
    for s in range(seed, seed + essais):
        split = _un_decoupage(df, s)
        e = ecart_cible(df, split)
        if e < score:
            meilleur, score = split, e
    print(f'Découpage retenu sur {essais} tirages : écart maximal à 15 % = {score:.1%}')
    return pd.Series(meilleur, index=df.index)


def normaliser(df: pd.DataFrame, sortie: Path):
    """Moyenne et écart-type par bande de fréquence, sur l'entraînement seulement (C1)."""
    somme, somme2, n = np.zeros(C.N_MELS), np.zeros(C.N_MELS), 0
    for f in df.loc[df.split == 'train', 'logmel']:
        x = np.load(sortie / f).astype(np.float64)
        somme += x.sum(1); somme2 += (x ** 2).sum(1); n += x.shape[1]
    moy = somme / n
    ecart = np.sqrt(np.maximum(somme2 / n - moy ** 2, 0))
    np.savez(sortie / 'normalisation.npz', moyenne=moy.astype(np.float32), ecart_type=ecart.astype(np.float32))


def verifier_et_afficher(df: pd.DataFrame) -> dict:
    g = {s: set(df.loc[df.split == s, 'groupe']) for s in ('train', 'val', 'test')}
    assert not (g['train'] & g['val'] or g['train'] & g['test'] or g['val'] & g['test']), 'fuite entre parties'
    t = pd.crosstab(df['label'], df['split'])[['train', 'val', 'test']]
    t['% test'] = (100 * t['test'] / t.sum(axis=1)).round(1)
    print('\nDécoupage (clips) :')
    print(t)
    return g


def redecouper(sortie: Path, seed: int):
    """Refait seulement le découpage et la normalisation, sans recalculer les spectrogrammes."""
    df = pd.read_csv(sortie / 'manifest.csv')
    df['split'] = decouper(df, seed)
    g = verifier_et_afficher(df)
    normaliser(df, sortie)
    df.to_csv(sortie / 'manifest.csv', index=False)
    rapport = json.load(open(sortie / 'rapport_preparation.json'))
    rapport['par_classe_et_partie'] = pd.crosstab(df['label'], df['split']).to_dict()
    rapport['enregistrements_par_partie'] = {s: len(v) for s, v in g.items()}
    json.dump(rapport, open(sortie / 'rapport_preparation.json', 'w'), indent=2, ensure_ascii=False)
    print(f'Manifest et normalisation mis à jour dans {sortie}')


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--donnees', type=Path, help='dossier contenant IDMT_Traffic, MELAUDIS_*, us8k_filtered')
    a.add_argument('--sortie', type=Path, required=True)
    a.add_argument('--seed', type=int, default=C.SEED)
    a.add_argument('--redecouper', action='store_true',
                   help='refaire seulement le découpage et la normalisation (spectrogrammes déjà calculés)')
    args = a.parse_args(argv)
    sortie = args.sortie
    if args.redecouper:
        return redecouper(sortie, args.seed)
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

    # 4. Découpage par enregistrement (meilleur de 200 tirages) ; 5. normalisation par bande
    df['split'] = decouper(df, args.seed)
    g = verifier_et_afficher(df)
    normaliser(df, sortie)

    df.to_csv(sortie / 'manifest.csv', index=False)
    rapport = json.load(open(sortie / 'rapport_preparation.json'))
    rapport['par_classe_et_partie'] = pd.crosstab(df['label'], df['split']).to_dict()
    rapport['enregistrements_par_partie'] = {s: len(v) for s, v in g.items()}
    json.dump(rapport, open(sortie / 'rapport_preparation.json', 'w'), indent=2, ensure_ascii=False)
    print(f'Manifest et normalisation mis à jour dans {sortie}')


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--donnees', type=Path, help='dossier contenant IDMT_Traffic, MELAUDIS_*, us8k_filtered')
    a.add_argument('--sortie', type=Path, required=True)
    a.add_argument('--seed', type=int, default=C.SEED)
    a.add_argument('--redecouper', action='store_true',
                   help='refaire seulement le découpage et la normalisation (spectrogrammes déjà calculés)')
    args = a.parse_args(argv)
    sortie = args.sortie
    if args.redecouper:
        return redecouper(sortie, args.seed)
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
