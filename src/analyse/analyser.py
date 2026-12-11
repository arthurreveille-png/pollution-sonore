"""Analyse d'enregistrements continus (ex. 24 h à une intersection) par le CNN et par YAMNet modifié.

    python -m src.analyse.analyser data/terrain/mairie --cnn runs/cnn/<date> --yamnet runs/yamnet/<date>
           --sortie rapports/mairie [--masquer-tram]

Les deux modèles voient EXACTEMENT les mêmes fenêtres : 2 s, une toutes les secondes, le même premier
canal. Aucune étiquette n'existe : on décrit ce que chaque modèle « entend », on ne mesure pas sa justesse.

Sorties (dans --sortie) :
  fenetres.csv             une ligne par fenêtre : heure, niveau, classe et confiance de chaque modèle
  probas_<modele>.npz      probabilités des 10 classes pour chaque fenêtre (permet de refaire l'analyse)
  evenements_<modele>.csv  fenêtres consécutives de même classe (hors fond) fusionnées en événements
  horaire_<modele>.csv     par heure : événements et minutes de présence de chaque classe
  niveaux_horaires.csv     par heure : niveau moyen énergétique et percentiles (dBFS relatifs)
  accord.csv               classe CNN x classe YAMNet, en nombre de fenêtres
  resume.json              chiffres clés
  *.png                    graphiques
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.cnn import audio as A, config as C
from src.cnn.modele import AudioClassifier
from src.yamnet import frontal as YF
from src.yamnet.entrainer import ModuleYAMNet

EXTENSIONS = {'.wav', '.flac', '.mp3', '.ogg'}
CLASSES = C.CLASSES
NOMS_FR = {'BG': 'Fond sonore', 'MC': 'Deux-roues', 'Car': 'Voiture', 'Bus': 'Bus', 'Truck': 'Camion',
           'Tram': 'Tram', 'Horn': 'Klaxon', 'Dog': 'Chien', 'Construction': 'Chantier', 'Siren': 'Sirène'}
HEURE_RE = re.compile(r'(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[_T\- ]?(\d{2})[-_:hH]?(\d{2})[-_:mM]?(\d{2})')


CORRESPONDANCE: dict[str, datetime] = {}


def charger_correspondance(csv: Path):
    """Table « Fichier ; HeureReelle » : l'horloge d'un capteur peut être fausse (mairie : décalage de
    188 jours). L'heure réelle de la table prime sur celle du nom."""
    t = pd.read_csv(csv, sep=None, engine='python', encoding='utf-8-sig')
    col_f = next(c for c in t.columns if c.lower().startswith('fichier'))
    col_h = next(c for c in t.columns if 'heure' in c.lower())
    CORRESPONDANCE.update({Path(f).name: pd.Timestamp(h).to_pydatetime() for f, h in zip(t[col_f], t[col_h])})
    print(f'Correspondance des heures : {len(CORRESPONDANCE)} fichiers ({csv.name})')


def horodatage(f: Path) -> datetime | None:
    """Heure réelle de début : table de correspondance, sinon nom (ex. bruit_20260526_175204.wav), sinon None."""
    if f.name in CORRESPONDANCE:
        return CORRESPONDANCE[f.name]
    m = HEURE_RE.search(f.stem)
    if not m:
        return None
    try:
        return datetime(*map(int, m.groups()))
    except ValueError:
        return None


class DeuxModeles:
    def __init__(self, run_cnn: Path, run_yam: Path, device: str):
        self.device = device
        self.cnn = AudioClassifier.load_from_checkpoint(run_cnn / 'modele.ckpt', map_location=device, strict=True).eval()
        n = np.load(run_cnn / 'normalisation.npz')
        self.moy, self.ect = n['moyenne'][:, None], n['ecart_type'][:, None]
        self.yam = ModuleYAMNet.load_from_checkpoint(run_yam / 'modele.ckpt', map_location=device, strict=True).eval()
        self.frontal = YF.Frontal().to(device)

    @torch.no_grad()
    def probas(self, y22: np.ndarray, y16: np.ndarray, debuts_s: np.ndarray):
        """Probabilités des deux modèles pour les fenêtres de 2 s commençant à `debuts_s`."""
        f22 = [y22[int(d * C.SR): int(d * C.SR) + C.N_ECH] for d in debuts_s]
        x = np.stack([(A.logmel(f) - self.moy) / (self.ect + 1e-6) for f in f22])[:, None].astype(np.float32)
        p_cnn = torch.softmax(self.cnn(torch.from_numpy(x).to(self.device)), 1).cpu().numpy()
        f16 = np.stack([y16[int(d * YF.SR): int(d * YF.SR) + YF.N_ECH] for d in debuts_s]).astype(np.float32)
        p_yam = torch.softmax(self.yam(self.frontal(torch.from_numpy(f16).to(self.device))), 1).cpu().numpy()
        niveaux = [A.niveau_dbfs(f) for f in f22]
        return p_cnn, p_yam, niveaux


def analyser_fichiers(fichiers, modeles: DeuxModeles, pas_s: float = 1.0, lot: int = 256):
    lignes, P_cnn, P_yam, couverture = [], [], [], []
    t_suivant = None
    illisibles = []
    for k, f in enumerate(fichiers):
        try:
            info = sf.info(str(f))
            y, sr = sf.read(str(f), dtype='float32', always_2d=True)
        except Exception as e:                  # fichier coupé ou corrompu : signalé, pas bloquant
            illisibles.append(f.name)
            print(f'  [{k + 1}/{len(fichiers)}] {f.name} : ILLISIBLE, ignoré ({type(e).__name__})', flush=True)
            continue
        if info.duration < C.DUREE_S:
            illisibles.append(f.name)
            print(f'  [{k + 1}/{len(fichiers)}] {f.name} : trop court ({info.duration:.1f} s), ignoré', flush=True)
            continue
        debut = horodatage(f) or t_suivant or datetime(2000, 1, 1)
        y = y[:, 0]                                                   # premier canal (B6)
        y22 = librosa.resample(y, orig_sr=sr, target_sr=C.SR)
        y16 = librosa.resample(y, orig_sr=sr, target_sr=YF.SR)
        debuts = np.arange(0, info.duration - C.DUREE_S + 1e-9, pas_s)
        for i in range(0, len(debuts), lot):
            d = debuts[i:i + lot]
            pc, py, niv = modeles.probas(y22, y16, d)
            P_cnn.append(pc.astype(np.float16)); P_yam.append(py.astype(np.float16))
            for dd, nv in zip(d, niv):
                lignes.append((f.name, debut + timedelta(seconds=float(dd)), float(dd), nv))
        t_suivant = debut + timedelta(seconds=info.duration)
        couverture.append((debut, info.duration))
        print(f'  [{k + 1}/{len(fichiers)}] {f.name} : {len(debuts)} fenêtres ({info.duration / 60:.0f} min, '
              f'début {debut:%d/%m %H:%M:%S})', flush=True)
    df = pd.DataFrame(lignes, columns=['fichier', 'heure', 'debut_dans_fichier_s', 'niveau_dbfs_relatif'])
    cov = pd.DataFrame(couverture, columns=['debut', 'duree_s'])
    minutes = cov.groupby(cov['debut'].dt.floor('h'))['duree_s'].sum() / 60
    minutes.index.name = 'heure'
    return (df, np.concatenate(P_cnn).astype(np.float32), np.concatenate(P_yam).astype(np.float32),
            minutes.rename('minutes_enregistrees'), illisibles)


def classes(P: np.ndarray, masquer_tram: bool):
    P = P.copy()
    if masquer_tram:
        P[:, CLASSES.index('Tram')] = 0
        P /= P.sum(1, keepdims=True)
    k = P.argmax(1)
    return np.array(CLASSES)[k], P[np.arange(len(P)), k]


def evenements(df: pd.DataFrame, col: str, conf: str, pas_s: float) -> pd.DataFrame:
    """Fenêtres consécutives (même fichier, même classe hors fond) -> un événement."""
    d = df[['fichier', 'heure', col, conf, 'niveau_dbfs_relatif']].copy()
    rupture = (d[col] != d[col].shift()) | (d['fichier'] != d['fichier'].shift()) | \
              ((d['heure'] - d['heure'].shift()).dt.total_seconds() > pas_s * 1.5)
    d['ev'] = rupture.cumsum()
    e = d[d[col] != 'BG'].groupby('ev').agg(classe=(col, 'first'), debut=('heure', 'first'), fin=('heure', 'last'),
                                            fenetres=(col, 'size'), confiance_moy=(conf, 'mean'),
                                            niveau_max=('niveau_dbfs_relatif', 'max'), fichier=('fichier', 'first'))
    e['fin'] = e['fin'] + timedelta(seconds=C.DUREE_S)
    e['duree_s'] = (e['fin'] - e['debut']).dt.total_seconds()
    return e.reset_index(drop=True)


def niveau_energetique(dbfs: pd.Series) -> float:
    return float(10 * np.log10(np.mean(10 ** (dbfs / 10))))


def graphiques(df, horaires, niv_h, accord, sortie: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    couleurs = dict(zip([c for c in CLASSES if c != 'BG'],
                        ['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2', '#EECA3B', '#B279A2', '#FF9DA6', '#9D755D']))
    for nom, h in horaires.items():
        ev = h.pivot_table(index='heure', columns='classe', values='evenements_par_heure', fill_value=0)
        ev = ev[[c for c in couleurs if c in ev.columns]]
        ax = ev.plot.bar(stacked=True, figsize=(12, 4), color=[couleurs[c] for c in ev.columns], width=0.85)
        ax.set_xticklabels([t.strftime('%d/%m %Hh') for t in ev.index], rotation=60, fontsize=7)
        ax.set_ylabel("événements par heure\n(ramenés à 60 min enregistrées)", fontsize=8); ax.set_xlabel('')
        ax.set_title(f'{nom} : événements détectés par heure')
        ax.legend([NOMS_FR[c] for c in ev.columns], ncol=5, fontsize=8, frameon=False)
        plt.tight_layout(); plt.savefig(sortie / f'activite_horaire_{nom.lower()}.png', dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.fill_between(niv_h['heure'], niv_h['p10'], niv_h['p90'], alpha=0.25, label='10 % - 90 % des fenêtres')
    ax.plot(niv_h['heure'], niv_h['niveau_energetique'], label='niveau moyen énergétique')
    ax.set_ylabel('dBFS (relatif, micro non calibré)'); ax.legend(frameon=False, fontsize=8)
    ax.set_title('Niveau sonore heure par heure'); plt.tight_layout()
    plt.savefig(sortie / 'niveau_horaire.png', dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(7, 6))
    a = accord.div(accord.sum(1), axis=0).fillna(0)
    ax.imshow(a.values, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(a.columns)), [NOMS_FR[c] for c in a.columns], rotation=60, fontsize=8)
    ax.set_yticks(range(len(a.index)), [NOMS_FR[c] for c in a.index], fontsize=8)
    ax.set_xlabel('YAMNet'); ax.set_ylabel('CNN'); ax.set_title('Accord entre les modèles (par ligne)')
    plt.tight_layout(); plt.savefig(sortie / 'accord_modeles.png', dpi=150); plt.close()


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('entree', type=Path, help='dossier (ou fichier) audio')
    a.add_argument('--cnn', type=Path, required=True)
    a.add_argument('--yamnet', type=Path, required=True)
    a.add_argument('--sortie', type=Path, default=Path('rapports/analyse'))
    a.add_argument('--pas', type=float, default=1.0, help='secondes entre deux fenêtres (défaut 1)')
    a.add_argument('--masquer-tram', action='store_true', help='site sans tram : classe Tram interdite')
    a.add_argument('--correspondance', type=Path, help='table Fichier ; HeureReelle (horloge du capteur fausse)')
    args = a.parse_args(argv)
    if args.correspondance:
        charger_correspondance(args.correspondance)
    args.sortie.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    fichiers = [args.entree] if args.entree.is_file() else \
        sorted((f for f in args.entree.rglob('*') if f.suffix.lower() in EXTENSIONS),
               key=lambda f: (horodatage(f) or datetime.max, f.name))
    sans_heure = sum(horodatage(f) is None for f in fichiers)
    print(f'{len(fichiers)} fichiers ({sans_heure} sans heure dans le nom : placés à la suite du précédent) | calcul sur {device}')
    df, P_cnn, P_yam, minutes_h, illisibles = analyser_fichiers(fichiers, DeuxModeles(args.cnn, args.yamnet, device), args.pas)
    np.savez_compressed(args.sortie / 'probas_cnn.npz', p=P_cnn.astype(np.float16), classes=CLASSES)
    np.savez_compressed(args.sortie / 'probas_yamnet.npz', p=P_yam.astype(np.float16), classes=CLASSES)

    df['cnn'], df['cnn_conf'] = classes(P_cnn, args.masquer_tram)
    df['yamnet'], df['yamnet_conf'] = classes(P_yam, args.masquer_tram)
    df['heure_ronde'] = df['heure'].dt.floor('h')
    df.to_csv(args.sortie / 'fenetres.csv', index=False)

    horaires, resume = {}, {'fichiers': len(fichiers), 'fichiers_ignores': illisibles, 'fenetres': int(len(df)),
                            'duree_h': round(len(df) * args.pas / 3600, 2),
                            'debut': str(df['heure'].min()), 'fin': str(df['heure'].max()),
                            'tram_masque': args.masquer_tram, 'modeles': {}}
    for nom, col in [('CNN', 'cnn'), ('YAMNet', 'yamnet')]:
        e = evenements(df, col, f'{col}_conf', args.pas)
        e.to_csv(args.sortie / f'evenements_{nom.lower()}.csv', index=False)
        e['heure'] = e['debut'].dt.floor('h')
        nb = e.groupby(['heure', 'classe']).size().rename('evenements')
        presence = df.groupby(['heure_ronde', col]).size().rename('minutes_presence') * args.pas / 60
        presence.index.names = ['heure', 'classe']
        h = pd.concat([nb, presence], axis=1).fillna(0).reset_index()
        h = h.merge(minutes_h.reset_index(), on='heure', how='left')
        # comptage ramené à une heure complète d'enregistrement (1re et dernière heures incomplètes)
        h['evenements_par_heure'] = (h['evenements'] * 60 / h['minutes_enregistrees']).round(1)
        h.to_csv(args.sortie / f'horaire_{nom.lower()}.csv', index=False)
        horaires[nom] = h
        resume['modeles'][nom] = {
            'part_du_temps_par_classe': (df[col].value_counts(normalize=True).round(4)).to_dict(),
            'evenements_par_classe': e['classe'].value_counts().to_dict(),
            'confiance_mediane': round(float(df[f'{col}_conf'].median()), 3),
            'part_fenetres_confiance_sous_0_6': round(float((df[f'{col}_conf'] < 0.6).mean()), 4)}
    niv = df.groupby('heure_ronde')['niveau_dbfs_relatif']
    niv_h = pd.DataFrame({'niveau_energetique': niv.apply(niveau_energetique),
                          'p10': niv.quantile(0.1), 'p50': niv.quantile(0.5), 'p90': niv.quantile(0.9)}).reset_index()
    niv_h = niv_h.rename(columns={'heure_ronde': 'heure'}).merge(minutes_h.reset_index(), on='heure', how='left')
    niv_h.to_csv(args.sortie / 'niveaux_horaires.csv', index=False)
    accord = pd.crosstab(df['cnn'], df['yamnet']).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    accord.to_csv(args.sortie / 'accord.csv')
    resume['minutes_enregistrees_par_heure'] = {str(k): round(v, 1) for k, v in minutes_h.items()}
    resume['accord_global'] = round(float((df['cnn'] == df['yamnet']).mean()), 4)
    resume['accord_hors_fond'] = round(float((df['cnn'] == df['yamnet'])[(df['cnn'] != 'BG') | (df['yamnet'] != 'BG')].mean()), 4)
    json.dump(resume, open(args.sortie / 'resume.json', 'w'), indent=2, ensure_ascii=False, default=str)
    graphiques(df, horaires, niv_h, accord, args.sortie)
    print(json.dumps(resume, indent=2, ensure_ascii=False, default=str))
    print(f'\nRésultats dans {args.sortie}')


if __name__ == '__main__':
    main()
