"""Génère un faux jeu de données qui imite l'organisation et les pièges des vraies bases.

    python tests/donnees_factices.py /tmp/faux_data

Pièges reproduits : jumeaux micro ME/SE d'IDMT (A1), extraits UrbanSound8K d'un même fsID (A2),
fonds Melaudis de 2 s tirés d'un même enregistrement (A3), fichiers Melaudis multi-véhicules et
vélos (B2, B3), clips de 1,9999 s, clips trop courts, formats variés (8/16/24 bits, flottant, mono,
stéréo, 44,1/48 kHz) (B5).
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

rng = np.random.default_rng(0)
FREQ = {'BG': 0, 'MC': 900, 'Car': 300, 'Bus': 150, 'Truck': 80, 'Tram': 500,
        'Horn': 420, 'Dog': 700, 'Construction': 2000, 'Siren': 1200, 'Bic': 1500}


def son(classe, duree, sr, canaux=1):
    t = np.arange(int(duree * sr)) / sr
    y = rng.normal(0, 0.02, len(t))
    if FREQ[classe]:
        y += 0.3 * np.sin(2 * np.pi * (FREQ[classe] + rng.normal(0, 5)) * t) * np.exp(-((t - t.mean()) / (duree / 4)) ** 2)
    y = y.astype('float32')
    return np.stack([y, 0.9 * y], 1) if canaux == 2 else y


def main(racine, n=30):
    R = Path(racine)
    # IDMT : chaque passage en deux fichiers (ME_CH12 et SE_CH34), stéréo 48 kHz 2 s
    (R / 'IDMT_Traffic/audio').mkdir(parents=True, exist_ok=True)
    (R / 'IDMT_Traffic/annotation').mkdir(parents=True, exist_ok=True)
    noms = []
    for i in range(n):
        for code, c in [('C', 'Car'), ('M', 'MC'), ('B', 'Bus'), ('T', 'Truck')]:
            base = f'2019-10-{10 + i % 5:02d}-08-40_Lieu-{i % 3}_30Kmh_{1000000 + i}_M_D_{code}R'
            y = son(c, 2.0, 48000, 2)
            for mic in ('ME_CH12', 'SE_CH34'):
                noms.append(f'{base}_{mic}.wav')
                sf.write(R / 'IDMT_Traffic/audio' / noms[-1], y + rng.normal(0, 0.005, y.shape).astype('f4'), 48000)
        for mic in ('ME_CH12', 'SE_CH34'):
            noms.append(f'2019-10-{10 + i % 5:02d}-08-40_Lieu-{i % 3}_30Kmh_{2000000 + i}_{mic}-BG.wav')
            sf.write(R / 'IDMT_Traffic/audio' / noms[-1], son('BG', 2.0, 48000, 2), 48000)
    (R / 'IDMT_Traffic/annotation/idmt_traffic_all.txt').write_text('\n'.join(noms))

    # Melaudis véhicules : stéréo 48 kHz, ~2 s (dont 1,99998 s), multi-véhicules et vélos
    for i in range(n):
        d = R / 'MELAUDIS_Vehicles' / f'SW_0{i % 3}'
        d.mkdir(parents=True, exist_ok=True)
        for etiquette, c in [('1V-Car', 'Car'), ('1V-Tram', 'Tram'), ('1V-Truck', 'Truck'), ('1V-Bus', 'Bus'),
                             ('1V-MC', 'MC'), ('0V-NoV', 'BG'), ('1V-Bic', 'Bic'), ('2V-CarTruck', 'Car')]:
            duree = 1.99998 if i % 4 == 0 else 2.0
            sf.write(d / f'2023-08-04_12-{i}-33.0-Swanston{i % 3}_FF_{etiquette}_L1_1Lane_LR_stereo.wav',
                     son(c, duree, 48000, 2), 48000)

    # Melaudis fonds : fenêtres de 2 s, mono 48 kHz, plusieurs par enregistrement (même heure)
    (R / 'MELAUDIS_BG').mkdir(parents=True, exist_ok=True)
    for i in range(n * 2):
        sf.write(R / 'MELAUDIS_BG' / f'BG_Fitzroy{i % 2}_2024-02-09_{13 + i % 4}-{i}-4.0.wav', son('BG', 2.0, 48000), 48000)

    # UrbanSound8K filtré : formats hétérogènes, plusieurs extraits par fsID, durées 1,4 à 4 s
    formats = [(44100, 2, 'PCM_24'), (48000, 1, 'PCM_16'), (22050, 1, 'PCM_U8'), (96000, 2, 'FLOAT')]
    for c in ['Horn', 'Dog', 'Construction', 'Siren']:
        for i in range(n):
            split = ['train', 'val', 'test'][i % 3]
            d = R / 'us8k_filtered' / split / c
            d.mkdir(parents=True, exist_ok=True)
            sr, ch, sub = formats[i % 4]
            duree = 1.4 if i % 10 == 0 else 4.0
            sf.write(d / f'{50000 + 100 * ['Horn', 'Dog', 'Construction', 'Siren'].index(c) + i // 2}-{c[:1]}-0-{i % 2}.wav', son(c, duree, sr, ch), sr, subtype=sub)

    # Un enregistrement « terrain » continu de 30 s pour tester l'inférence
    y = np.concatenate([son('BG', 10, 48000), son('Car', 4, 48000), son('BG', 6, 48000),
                        son('Siren', 4, 48000), son('BG', 6, 48000)])
    (R / 'terrain').mkdir(exist_ok=True)
    sf.write(R / 'terrain/test_30s.wav', y, 48000)
    print('Faux jeu de données créé dans', R)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30)
