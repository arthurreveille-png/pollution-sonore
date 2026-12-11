"""Audit des données d'entraînement (étape 2 : B5, B6, A1, A3).

    python -m src.donnees.audit --brut data/brut --sortie docs/audit_donnees.json

1. Formats (B5) : pour CHAQUE fichier (en-tête seulement, rapide) : fréquence, canaux, encodage,
   durée, fichiers illisibles ; part des clips trop courts pour une fenêtre de 2 s.
2. Stéréo -> mono (B6) : sur un échantillon de fichiers stéréo, corrélation entre canaux, décalage
   entre les deux micros et perte d'énergie par bande quand on fait la moyenne des canaux. Un décalage
   de τ secondes crée des annulations (filtre en peigne) aux fréquences (2k+1)/(2τ).
3. Noms de fichiers (A1, A3, B2) : jumeaux de micros IDMT, structure des noms Melaudis, taille des
   groupes de fonds sonores.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

BANDES = {'graves 50-500 Hz': (50, 500), 'médiums 500-2000 Hz': (500, 2000), 'aigus 2-8 kHz': (2000, 8000)}


def formats(fichiers: list[Path]) -> tuple[pd.DataFrame, list[str]]:
    lignes, illisibles = [], []
    for f in fichiers:
        try:
            i = sf.info(str(f))
            lignes.append((f, i.samplerate, i.channels, i.subtype, i.duration))
        except Exception:
            illisibles.append(str(f))
    return pd.DataFrame(lignes, columns=['path', 'sr', 'canaux', 'encodage', 'duree_s']), illisibles


def stereo(fichiers: list[Path], n: int, seed: int = 0) -> dict:
    """Corrélation L/R, décalage entre micros, perte d'énergie par bande en moyennant les canaux."""
    rng = np.random.default_rng(seed)
    choix = [fichiers[i] for i in rng.choice(len(fichiers), size=min(n, len(fichiers)), replace=False)]
    corr, retards, pics, pertes = [], [], [], {b: [] for b in BANDES}
    for f in choix:
        y, sr = sf.read(str(f), dtype='float64', always_2d=True)
        if y.shape[1] < 2 or len(y) < sr // 10:
            continue
        g, d = y[:, 0] - y[:, 0].mean(), y[:, 1] - y[:, 1].mean()
        if g.std() == 0 or d.std() == 0:
            continue
        corr.append(float(np.corrcoef(g, d)[0, 1]))
        # Décalage par intercorrélation (limitée à ±5 ms)
        nfft = 1 << int(np.ceil(np.log2(2 * len(g))))
        xc = np.fft.irfft(np.fft.rfft(g, nfft) * np.conj(np.fft.rfft(d, nfft)), nfft)
        lmax = int(0.005 * sr)
        xc = np.concatenate([xc[-lmax:], xc[:lmax + 1]])
        k = int(np.argmax(np.abs(xc)))
        retards.append(abs(k - lmax) / sr * 1000)
        pics.append(float(np.abs(xc[k]) / (np.linalg.norm(g) * np.linalg.norm(d))))   # 1 = même son décalé
        # Perte par bande : énergie de la moyenne / énergie moyenne des deux canaux
        freqs = np.fft.rfftfreq(len(g), 1 / sr)
        Pg, Pd, Pm = (np.abs(np.fft.rfft(s)) ** 2 for s in (g, d, (g + d) / 2))
        for b, (lo, hi) in BANDES.items():
            m = (freqs >= lo) & (freqs < hi)
            if m.any():
                pertes[b].append(float(10 * np.log10(Pm[m].sum() / ((Pg[m].sum() + Pd[m].sum()) / 2 + 1e-20) + 1e-20)))
    if not corr:
        return {'fichiers_analyses': 0}
    retard, pic = float(np.median(retards)), float(np.median(pics))
    fiable = pic > 0.3                    # sinon les canaux sont trop différents : décalage non défini
    return {
        'fichiers_analyses': len(corr),
        'correlation_mediane': round(float(np.median(corr)), 3),
        'ressemblance_max_apres_decalage': round(pic, 3),
        'retard_median_ms': round(retard, 3) if fiable else None,
        'premiere_annulation_hz': round(1000 / (2 * retard)) if fiable and retard > 0 else None,
        'perte_mediane_db_par_bande': {b: round(float(np.median(v)), 2) for b, v in pertes.items() if v},
        'lecture': ('0 dB : canaux identiques ; -3 dB : canaux indépendants ; nettement sous -3 dB dans '
                    'une bande : annulations dues au décalage entre micros (filtre en peigne).'),
    }


def resume_formats(df: pd.DataFrame, illisibles: list[str], duree_min: float) -> dict:
    if df.empty:
        return {'fichiers': 0, 'illisibles': len(illisibles)}
    return {
        'fichiers': int(len(df) + len(illisibles)),
        'illisibles': len(illisibles),
        'exemples_illisibles': illisibles[:5],
        'frequences_hz': {int(k): int(v) for k, v in df['sr'].value_counts().items()},
        'canaux': {int(k): int(v) for k, v in df['canaux'].value_counts().items()},
        'encodages': {str(k): int(v) for k, v in df['encodage'].value_counts().items()},
        'duree_s': {q: round(float(df['duree_s'].quantile(p)), 3)
                    for q, p in [('min', 0), ('p05', .05), ('mediane', .5), ('max', 1)]},
        f'part_plus_courts_que_{duree_min}s': round(float((df['duree_s'] < duree_min - 0.05).mean()), 4),
    }


def noms_idmt(dossier: Path) -> dict:
    vehicules = [p.stem for p in (dossier / 'audio').glob('*.wav') if '-BG' not in p.name]
    passages = Counter(re.sub(r'_(ME|SE)_CH\d+$', '', s) for s in vehicules)
    return {'fichiers_vehicules': len(vehicules), 'passages': len(passages),
            'passages_en_deux_exemplaires': sum(v == 2 for v in passages.values()),
            'repartition_exemplaires': {int(k): int(v) for k, v in Counter(passages.values()).items()}}


def noms_melaudis(veh: Path, bg: Path) -> dict:
    motifs = Counter()
    for p in veh.rglob('*.wav'):
        m = re.search(r'(\d+)V-([A-Za-z]+)', p.name)
        motifs[f'{m.group(1)}V-{m.group(2)}' if m else 'non reconnu'] += 1
    groupes = Counter()
    exemples = []
    for p in bg.rglob('*.wav'):
        parts = p.stem.split('_')
        groupes[f'{parts[1]}_{parts[2]}_{parts[3].split("-")[0]}h' if len(parts) >= 4 else p.stem] += 1
        if len(exemples) < 5:
            exemples.append(p.name)
    tailles = np.array(list(groupes.values())) if groupes else np.array([0])
    return {
        'vehicules_par_motif': dict(motifs.most_common()),
        'fonds_exemples_de_noms': exemples,
        'fonds_groupes_site_date_heure': len(groupes),
        'fonds_taille_des_groupes': {'min': int(tailles.min()), 'mediane': float(np.median(tailles)),
                                     'max': int(tailles.max())},
    }


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--brut', type=Path, required=True)
    a.add_argument('--sortie', type=Path, default=Path('audit_donnees.json'))
    a.add_argument('--echantillon-stereo', type=int, default=300)
    a.add_argument('--duree-min', type=float, default=2.0)
    args = a.parse_args(argv)

    rapport = {'formats': {}, 'stereo_vers_mono': {}}
    for base in ['IDMT_Traffic', 'MELAUDIS_Vehicles', 'MELAUDIS_BG', 'UrbanSound8K', 'us8k_filtered']:
        d = args.brut / base
        if not d.exists():
            continue
        fichiers = sorted(d.rglob('*.wav'))
        print(f'{base} : {len(fichiers)} fichiers…', flush=True)
        df, ill = formats(fichiers)
        rapport['formats'][base] = resume_formats(df, ill, args.duree_min)
        st = df.loc[df['canaux'] >= 2, 'path'].tolist()
        if st:
            rapport['stereo_vers_mono'][base] = stereo(st, args.echantillon_stereo)
    if (args.brut / 'IDMT_Traffic').exists():
        rapport['noms_idmt'] = noms_idmt(args.brut / 'IDMT_Traffic')
    if (args.brut / 'MELAUDIS_Vehicles').exists() and (args.brut / 'MELAUDIS_BG').exists():
        rapport['noms_melaudis'] = noms_melaudis(args.brut / 'MELAUDIS_Vehicles', args.brut / 'MELAUDIS_BG')

    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rapport, open(args.sortie, 'w'), indent=2, ensure_ascii=False)
    print(json.dumps(rapport, indent=2, ensure_ascii=False))
    print('\nRapport :', args.sortie)


if __name__ == '__main__':
    main()
