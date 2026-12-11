"""Inspection ciblée après l'audit du 11/12 : noms Melaudis non reconnus, rangement des fonds Melaudis,
clips UrbanSound8K trop courts par classe.

    python -m src.donnees.inspecter --brut data\\brut
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import soundfile as sf

MEL_RE = re.compile(r'(\d+)V-([A-Za-z]+)')


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument('--brut', type=Path, required=True)
    args = a.parse_args(argv)
    b = args.brut

    print('=== 1. Melaudis véhicules : noms non reconnus ===')
    non = [p for p in (b / 'MELAUDIS_Vehicles').rglob('*.wav') if not MEL_RE.search(p.name)]
    print(f'{len(non)} fichiers. Répartition par dossier :')
    for d, n in Counter(p.parent.relative_to(b / 'MELAUDIS_Vehicles').as_posix() for p in non).most_common(25):
        print(f'  {n:>5}  {d}')
    print('Exemples (3 par dossier) :')
    vus = Counter()
    for p in sorted(non):
        d = p.parent.relative_to(b / 'MELAUDIS_Vehicles').as_posix()
        if vus[d] < 3:
            vus[d] += 1
            print(f'  {d}/{p.name}')
    print('Motifs des noms (chiffres remplacés par #) :')
    for m, n in Counter(re.sub(r'\d+', '#', p.stem) for p in non).most_common(15):
        print(f'  {n:>5}  {m}')

    print('\n=== 2. Melaudis fonds : rangement ===')
    bg = sorted((b / 'MELAUDIS_BG').rglob('*.wav'))
    print(f'{len(bg)} fichiers. Répartition par dossier :')
    for d, n in Counter(p.parent.relative_to(b / 'MELAUDIS_BG').as_posix() for p in bg).most_common(25):
        print(f'  {n:>5}  {d}')
    print('Exemples de noms :')
    for p in bg[:3] + bg[len(bg) // 2: len(bg) // 2 + 3] + bg[-3:]:
        print(f'  {p.relative_to(b / "MELAUDIS_BG").as_posix()}')
    print('Motifs des noms (chiffres remplacés par #) :')
    for m, n in Counter(re.sub(r'\d+', '#', p.stem) for p in bg).most_common(10):
        print(f'  {n:>5}  {m}')

    print('\n=== 3. UrbanSound8K : clips de moins de 2 s, par classe ===')
    meta = pd.read_csv(b / 'UrbanSound8K' / 'metadata' / 'UrbanSound8K.csv')
    meta = meta[meta['class'].isin(['car_horn', 'dog_bark', 'drilling', 'jackhammer', 'siren'])].copy()
    meta['duree'] = meta['end'] - meta['start']
    t = meta.groupby('class')['duree'].agg(
        total='size',
        moins_de_2s=lambda d: int((d < 1.95).sum()),
        moins_de_1s=lambda d: int((d < 1.0).sum()),
        mediane='median')
    t['part_perdue'] = (t['moins_de_2s'] / t['total']).map('{:.0%}'.format)
    print(t.round(2).to_string())
    # Contrôle : la durée des métadonnées correspond-elle aux fichiers ?
    ech = meta.sample(min(50, len(meta)), random_state=0)
    ecart = [abs(sf.info(str(b / 'UrbanSound8K' / 'audio' / f"fold{r['fold']}" / r['slice_file_name'])).duration
                 - r['duree']) for r in ech.to_dict('records')]
    print(f'Écart max durée fichier / métadonnées (50 fichiers) : {max(ecart):.3f} s')


if __name__ == '__main__':
    main()
