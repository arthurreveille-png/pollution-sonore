"""Audio 16 kHz pour YAMNet : EXACTEMENT les mêmes clips, le même passage de 2 s et le même découpage
que le CNN, pour que la comparaison finale soit équitable.

    python -m src.yamnet.preparer_audio --cnn data/prepare/cnn --sortie data/prepare/yamnet_audio_16k.npz

Pour chaque ligne du manifest du CNN :
  1. relit le fichier d'origine à 22 050 Hz et retrouve le début de la fenêtre de 2 s choisie pour le CNN ;
  2. relit le fichier à 16 kHz (fréquence de YAMNet) et découpe la même fenêtre (même instant de début).

Sortie : un .npz avec `audio` (N, 32 000) en int16 (~0,5 Go pour 8 000 clips) et le manifest aligné
(`manifest` : chemins, classes, groupes, parties train/val/test).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.cnn import audio, config as C

SR_YAMNET = 16000
N_YAMNET = int(SR_YAMNET * C.DUREE_S)            # 32 000 échantillons = 2 s


def main(argv=None):
    from pathlib import Path
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--cnn', type=Path, required=True, help='sortie de src.cnn.preparer (contient manifest.csv)')
    a.add_argument('--sortie', type=Path, required=True)
    args = a.parse_args(argv)

    m = pd.read_csv(args.cnn / 'manifest.csv')
    X = np.zeros((len(m), N_YAMNET), np.int16)
    debuts_s = np.zeros(len(m))
    for i, p in enumerate(m['path']):
        d22 = audio.debut_fenetre(audio.charger(p))                  # même fenêtre que le CNN
        if d22 is None:
            raise RuntimeError(f'{p} : clip écarté côté CNN, il ne devrait pas être dans le manifest')
        debuts_s[i] = d22 / C.SR
        y = audio.charger(p, sr=SR_YAMNET)
        d16 = int(round(debuts_s[i] * SR_YAMNET))
        clip = y[d16:d16 + N_YAMNET]
        clip = np.pad(clip, (0, N_YAMNET - len(clip)))
        X[i] = np.clip(np.round(clip * 32767), -32768, 32767).astype(np.int16)
        if (i + 1) % 500 == 0:
            print(f'  {i + 1}/{len(m)}', flush=True)

    m['debut_fenetre_s'] = debuts_s
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.sortie, audio=X, sr=SR_YAMNET,
             manifest=np.array(m.to_csv(index=False)), config=np.array(json.dumps({'duree_s': C.DUREE_S})))
    print(f'{len(m)} clips de {C.DUREE_S} s à {SR_YAMNET} Hz -> {args.sortie} '
          f'({args.sortie.stat().st_size / 1e6:.0f} Mo)')
    print(pd.crosstab(m['label'], m['split'])[['train', 'val', 'test']])


if __name__ == '__main__':
    main()
