"""Inventaire des trois bases : chemin, classe, base d'origine et ENREGISTREMENT d'origine.

L'identifiant `groupe` désigne l'enregistrement physique dont vient chaque fichier. Le découpage
entraînement/validation/test se fait par groupe, pour qu'aucun quasi-doublon ne soit de part et
d'autre (A1, A2, A3).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import CLASSES

COLONNES = ['path', 'label', 'source', 'groupe', 'site']


# ── IDMT-Traffic ─────────────────────────────────────────────────────────────────
# Véhicule : 2019-10-22-08-40_Fraunhofer-IDMT_30Kmh_1116695_M_D_CR_ME_CH12.wav
#            [0] date-heure [1] lieu [2] vitesse [3] position [4] [5] [6] véhicule+sens [7] micro [8] canal
# Fond     : ..._10077440_ME_CH12-BG.wav
IDMT_VEHICULES = {'C': 'Car', 'M': 'MC', 'B': 'Bus', 'T': 'Truck'}


def idmt(dossier: Path) -> tuple[pd.DataFrame, Counter]:
    ecarts, lignes = Counter(), []
    noms = [l.strip() for l in open(dossier / 'annotation' / 'idmt_traffic_all.txt') if l.strip()]
    for nom in noms:
        p = dossier / 'audio' / nom
        if not p.exists():
            ecarts['IDMT : fichier absent'] += 1
            continue
        parts = Path(nom).stem.split('_')
        if '-BG' in nom:
            label = 'BG'
            # A3 : les fenêtres de fond d'une même séance d'enregistrement restent ensemble
            groupe = 'IDMT_seance_' + '_'.join(parts[:3])
        else:
            if len(parts) < 9 or parts[6][:1] not in IDMT_VEHICULES:
                ecarts['IDMT : nom non reconnu'] += 1
                continue
            label = IDMT_VEHICULES[parts[6][0]]
            # A1 : un passage = deux fichiers (micro de mesure _SE_CH34 et micro MEMS _ME_CH12).
            # On retire micro et canal : les deux fichiers d'un passage ont le même groupe.
            groupe = 'IDMT_passage_' + '_'.join(parts[:7])
        lignes.append((str(p), label, 'IDMT', groupe, parts[1] if len(parts) > 1 else '?'))
    return pd.DataFrame(lignes, columns=COLONNES), ecarts


# ── Melaudis, véhicules ──────────────────────────────────────────────────────────
# Final_Veh/<site>/2023-08-04_12-6-33.0-Swanston7_FF_1V-MC_L1_1Lane_LR_stereo.wav   (passage)
# Final_Veh/<site>/2024-01-16_12-19-21.0-Nicholson2_TJN_NoV_L2_2Lanes_Idling_stereo.wav (ralenti)
MEL_RE = re.compile(r'(\d+)V-([A-Za-z]+)')
MEL_TYPES = {'Car': 'Car', 'Truck': 'Truck', 'Bus': 'Bus', 'MC': 'MC', 'Tram': 'Tram'}
MEL_HEURE = re.compile(r'^(\d{4}-\d{2}-\d{2})_(\d+)-(\d+)-([\d.]+)-')   # date_h-m-s.s- en tête du nom


def sequences(df: pd.DataFrame, prefixe: str, ecart_max_s: float = 2.0) -> pd.Series:
    """Groupe = suite de clips d'un même site et d'un même jour qui se suivent à moins de `ecart_max_s`.

    Les clips de 2 s distants de moins de 2 s partagent du son (Melaudis découpe le ralenti avec un
    pas de 1 s) : ils doivent rester du même côté du découpage (A3)."""
    groupe = pd.Series(index=df.index, dtype=object)
    for (site, jour), g in df.groupby(['site', 'jour']):
        g = g.sort_values('t_s')
        num = (g['t_s'].diff() > ecart_max_s).cumsum()
        groupe[g.index] = [f'{prefixe}_{site}_{jour}_{k}' for k in num]
    return groupe


def melaudis_vehicules(dossier: Path) -> tuple[pd.DataFrame, Counter]:
    ecarts, lignes = Counter(), []
    for p in sorted(dossier.rglob('*.wav')):
        if '_NoV_' in p.name and 'Idling' in p.name:       # ralenti au feu, aucun passage (décision du 11/12)
            label = 'BG'
        else:
            m = MEL_RE.search(p.name)
            if not m:
                ecarts['Melaudis : nom non reconnu'] += 1
                continue
            n, brut = int(m.group(1)), m.group(2)
            if brut == 'NoV':                              # aucun véhicule -> fond sonore (B3)
                label = 'BG'
            elif brut == 'Bic':                            # vélos retirés (B3, décision du 07/12)
                ecarts['Melaudis : vélo (retiré)'] += 1
                continue
            elif n == 1 and brut in MEL_TYPES:             # B2 : un seul véhicule, type sans ambiguïté
                label = MEL_TYPES[brut]
            else:                                          # B2 : plusieurs véhicules -> retiré
                ecarts['Melaudis : plusieurs véhicules (retiré)'] += 1
                continue
        h = MEL_HEURE.match(p.name)
        if h:
            jour, t_s = h.group(1), int(h.group(2)) * 3600 + int(h.group(3)) * 60 + float(h.group(4))
        else:
            jour, t_s = p.stem, 0.0                        # horodatage illisible : groupe à part
            ecarts['Melaudis : horodatage non reconnu (groupé seul)'] += 1
        lignes.append((str(p), label, 'MelVeh', None, p.parent.name, jour, t_s))
    df = pd.DataFrame(lignes, columns=COLONNES + ['jour', 't_s'])
    if len(df):
        df['groupe'] = sequences(df, 'MelVeh')
    return df[COLONNES], ecarts


# ── Melaudis, fonds sonores ──────────────────────────────────────────────────────
# _BG_Final/BG_Rathdowne2_2023-10-11_14-41-3.7_2455.5_3Lanes.wav
#   site, date, heure de DÉBUT de l'enregistrement continu, position (s) dans cet enregistrement.
#   Fenêtres de 2 s tous les 1 s : un enregistrement = un groupe (A3).
def melaudis_fond(dossier: Path) -> tuple[pd.DataFrame, Counter]:
    ecarts, lignes = Counter(), []
    for p in sorted(dossier.rglob('*.wav')):               # les fichiers sont dans un sous-dossier
        parts = p.stem.split('_')
        if len(parts) >= 5 and parts[0] == 'BG':
            site = re.sub(r'[^a-z0-9]', '', parts[1].lower())   # « swanston9 », « Swanston-9 » -> swanston9
            groupe = f'MelBG_{site}_{parts[2]}_{parts[3]}'
        else:
            site, groupe = '?', f'MelBG_{p.stem}'
            ecarts['Melaudis fond : nom non reconnu (groupé seul)'] += 1
        lignes.append((str(p), 'BG', 'MelBG', groupe, site))
    return pd.DataFrame(lignes, columns=COLONNES), ecarts


# ── UrbanSound8K (sous-ensemble filtré) ──────────────────────────────────────────
# us8k_filtered/{train,val,test}/{Classe}/fsID-classID-occurrenceID-sliceID.wav
def us8k(dossier: Path) -> tuple[pd.DataFrame, Counter]:
    ecarts, lignes = Counter(), []
    # A4 : le rangement train/val/test fourni est ignoré, on redécoupe nous-mêmes par fsID
    for p in sorted(dossier.glob('*/*/*.wav')):
        label = p.parent.name
        if label not in CLASSES:
            ecarts[f'US8K : classe inconnue {label}'] += 1
            continue
        fsid = p.stem.split('-')[0]
        lignes.append((str(p), label, 'US8K', f'US8K_{fsid}', 'freesound'))  # A2 : groupe = fsID
    return pd.DataFrame(lignes, columns=COLONNES), ecarts


# ── UrbanSound8K (base officielle, telle que téléchargée sur Zenodo) ─────────────
# UrbanSound8K/metadata/UrbanSound8K.csv + audio/fold1..10/*.wav
# Correspondance avec les classes de l'ancien groupe (comptages identiques à son us8k_filtered :
# Horn 429, Dog 1000, Siren 929, Construction 2000 = 1000 drilling + 1000 jackhammer).
US8K_CLASSES = {'car_horn': 'Horn', 'dog_bark': 'Dog', 'drilling': 'Construction',
                'jackhammer': 'Construction', 'siren': 'Siren'}


def us8k_brut(dossier: Path) -> tuple[pd.DataFrame, Counter]:
    ecarts, lignes = Counter(), []
    meta = pd.read_csv(dossier / 'metadata' / 'UrbanSound8K.csv')
    for r in meta.to_dict('records'):
        label = US8K_CLASSES.get(r['class'])
        if label is None:
            continue                                       # 5 autres classes : hors périmètre
        p = dossier / 'audio' / f"fold{r['fold']}" / r['slice_file_name']
        if not p.exists():
            ecarts['US8K : fichier absent'] += 1
            continue
        # A2 : groupe = enregistrement Freesound d'origine (fsID, donné par les métadonnées)
        lignes.append((str(p), label, 'US8K', f"US8K_{r['fsID']}", 'freesound'))
    return pd.DataFrame(lignes, columns=COLONNES), ecarts


def inventaire(racine: Path) -> tuple[pd.DataFrame, Counter]:
    """Toutes les bases présentes sous `racine`.

    UrbanSound8K est lu dans sa version officielle (`UrbanSound8K/`) si elle est là, sinon dans le
    sous-ensemble préparé par l'ancien groupe (`us8k_filtered/`)."""
    morceaux, ecarts = [], Counter()
    us = ('UrbanSound8K', us8k_brut) if (racine / 'UrbanSound8K').exists() else ('us8k_filtered', us8k)
    for nom, f in [('IDMT_Traffic', idmt), ('MELAUDIS_Vehicles', melaudis_vehicules),
                   ('MELAUDIS_BG', melaudis_fond), us]:
        if (racine / nom).exists():
            df, e = f(racine / nom)
            morceaux.append(df)
            ecarts += e
        else:
            ecarts[f'{nom} : dossier absent'] += 1
    if not morceaux:
        raise FileNotFoundError(
            f'Aucune base trouvée dans {racine} (attendu : IDMT_Traffic/, MELAUDIS_Vehicles/, MELAUDIS_BG/, '
            f'UrbanSound8K/). Le téléchargement a-t-il réussi ? Contenu actuel : '
            f'{sorted(p.name for p in racine.iterdir()) if racine.exists() else "dossier inexistant"}')
    return pd.concat(morceaux, ignore_index=True), ecarts
