"""Analyse d'enregistrements continus avec le CNN corrigé.

    python -m src.cnn.inference runs/cnn/<exécution> enregistrements/ --sortie evenements.csv [--masquer-tram]

Fenêtres de 2 s tous les 1 s, chacune classée telle quelle : même format qu'à l'entraînement, sans
silence ajouté (B4). Les astuces non validées de l'ancien NB 06 sont retirées (E1 à E3) : pas de
fenêtres de 1 s, pas d'augmentation à l'inférence, pas de seuils réglés à la main.
Les fenêtres consécutives de même classe (hors fond sonore) forment un événement.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import audio, config as C
from .modele import AudioClassifier

EXTENSIONS = {'.wav', '.flac', '.ogg', '.mp3'}


class Analyseur:
    def __init__(self, run: Path, masquer_tram: bool = False):
        self.module = AudioClassifier.load_from_checkpoint(run / 'modele.ckpt', map_location='cpu', strict=True)  # E5
        self.module.eval()
        n = np.load(run / 'normalisation.npz')            # D2 : la normalisation livrée avec CE modèle
        self.moy, self.ect = n['moyenne'][:, None], n['ecart_type'][:, None]
        self.masquer_tram = masquer_tram                   # E4 : choix explicite, désactivé par défaut

    @torch.no_grad()
    def probas(self, fenetres: list[np.ndarray]) -> np.ndarray:
        x = np.stack([(audio.logmel(f) - self.moy) / (self.ect + 1e-6) for f in fenetres])[:, None]
        z = self.module(torch.from_numpy(x.astype(np.float32)))
        if self.masquer_tram:
            z[:, C.CLASS2IDX['Tram']] = -float('inf')
        return torch.softmax(z, 1).numpy()

    def fichier(self, chemin: Path):
        y = audio.charger(chemin)
        if len(y) < C.N_ECH:
            y = np.pad(y, (0, C.N_ECH - len(y)))
        pas = int(C.PAS_INFERENCE_S * C.SR)
        debuts = range(0, len(y) - C.N_ECH + 1, pas)
        fenetres = [y[d:d + C.N_ECH] for d in debuts]
        p = np.concatenate([self.probas(fenetres[i:i + 64]) for i in range(0, len(fenetres), 64)])
        evts, courant = [], None
        for d, f, pr in zip(debuts, fenetres, p):
            k = int(pr.argmax())
            t0, t1, niv = d / C.SR, (d + C.N_ECH) / C.SR, audio.niveau_dbfs(f)
            if courant and courant['classe'] == C.CLASSES[k]:
                courant['fin_s'] = t1; courant['probas'].append(pr[k]); courant['niv'] = max(courant['niv'], niv)
                continue
            if courant and courant['classe'] != 'BG':
                evts.append(courant)
            courant = {'classe': C.CLASSES[k], 'debut_s': t0, 'fin_s': t1, 'probas': [pr[k]], 'niv': niv}
        if courant and courant['classe'] != 'BG':
            evts.append(courant)
        return evts


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('run', type=Path, help="dossier d'une exécution de src.cnn.entrainer")
    a.add_argument('entrees', type=Path, nargs='+', help='fichiers audio ou dossiers')
    a.add_argument('--sortie', type=Path, default=Path('evenements.csv'))
    a.add_argument('--masquer-tram', action='store_true', help='interdire la classe Tram (site sans tram)')
    args = a.parse_args(argv)

    fichiers = sorted(f for e in args.entrees for f in ([e] if e.is_file() else e.rglob('*'))
                      if f.suffix.lower() in EXTENSIONS)
    an = Analyseur(args.run, args.masquer_tram)
    with open(args.sortie, 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['fichier', 'debut_s', 'fin_s', 'classe', 'proba_moyenne', 'niveau_max_dbfs_relatif'])
        for f in fichiers:
            evts = an.fichier(f)
            for e in evts:
                w.writerow([f.name, f"{e['debut_s']:.1f}", f"{e['fin_s']:.1f}", e['classe'],
                            f"{np.mean(e['probas']):.3f}", f"{e['niv']:.1f}"])
            print(f'{f.name} : {len(evts)} événement(s)')
    print(f'-> {args.sortie}')


if __name__ == '__main__':
    main()
