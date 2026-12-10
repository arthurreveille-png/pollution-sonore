"""Téléchargement et rangement des trois bases d'entraînement.

    python -m src.donnees.telecharger --archives /content/archives --brut /content/data/brut

Sources officielles (vérifiées le 10/12/2026) :
  IDMT-Traffic  https://zenodo.org/records/7551553   IDMT_Traffic.zip, 9,7 Go, CC BY-NC-ND 4.0
  UrbanSound8K  https://zenodo.org/record/1203745    UrbanSound8K.tar.gz, 6,0 Go, CC BY-NC 3.0
  Melaudis      https://figshare.com (article 27115870), CC BY 4.0 ; fichiers listés par l'API Figshare

Résultat (organisation lue par src/cnn/sources.py) :
  brut/IDMT_Traffic/{audio, annotation/idmt_traffic_all.txt}
  brut/UrbanSound8K/{audio/fold1..10, metadata/UrbanSound8K.csv}   seulement les 5 classes utiles
  brut/MELAUDIS_Vehicles/<site>/*.wav
  brut/MELAUDIS_BG/*.wav

Les téléchargements reprennent là où ils s'étaient arrêtés (wget -c) et sont contrôlés par MD5.
Avec --supprimer-archives, chaque archive est supprimée dès qu'elle est extraite (pic de disque ~25 Go).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

IDMT = ('https://zenodo.org/records/7551553/files/IDMT_Traffic.zip?download=1',
        'IDMT_Traffic.zip', '7ca2311ca32203aec5074a5fe933e343')
US8K = ('https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz?download=1',
        'UrbanSound8K.tar.gz', '9aa69802bbf37fb986f71ec1483a196e')
MELAUDIS_API = 'https://api.figshare.com/v2/articles/27115870'

# Classes UrbanSound8K gardées (identifiant de classe dans le nom fsID-classID-occ-slice.wav)
US8K_CLASSES_UTILES = {1: 'car_horn', 3: 'dog_bark', 4: 'drilling', 7: 'jackhammer', 8: 'siren'}


# ── Outils ───────────────────────────────────────────────────────────────────────
def md5(chemin: Path, bloc: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(chemin, 'rb') as f:
        while b := f.read(bloc):
            h.update(b)
    return h.hexdigest()


def telecharger(url: str, dest: Path, md5_attendu: str | None = None):
    """wget -c (reprise possible), puis contrôle MD5. Un fichier déjà complet n'est pas retéléchargé."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and md5_attendu and md5(dest) == md5_attendu:
        print(f'déjà présent et intègre : {dest.name}')
        return dest
    print(f'téléchargement : {dest.name}', flush=True)
    subprocess.run(['wget', '-c', '-q', '--show-progress', '--progress=dot:giga',
                    '--user-agent=Mozilla/5.0', '-O', str(dest), url], check=True)
    if md5_attendu:
        obtenu = md5(dest)
        if obtenu != md5_attendu:
            raise RuntimeError(f'{dest.name} : MD5 {obtenu} au lieu de {md5_attendu}. '
                               f'Supprimez le fichier et relancez.')
        print(f'  MD5 vérifié : {dest.name}')
    return dest


def trouver(racine: Path, nom: str, dossier: bool = True) -> Path:
    """Premier dossier (ou fichier) appelé `nom` sous `racine`, quelle que soit la profondeur.
    Un dossier qui ne contient qu'un sous-dossier du même nom (archive « emballée ») est traversé."""
    for p in sorted(racine.rglob(nom), key=lambda p: len(p.parts)):
        if p.is_dir() == dossier:
            while dossier and not any(p.glob('*.wav')):
                sous = [q for q in p.iterdir() if q.is_dir()]
                if len(sous) == 1 and sous[0].name == nom:
                    p = sous[0]
                else:
                    break
            return p
    raise FileNotFoundError(f'« {nom} » introuvable sous {racine}. Contenu : '
                            f'{sorted(q.name for q in racine.iterdir())[:20]}')


def deplacer(src: Path, dest: Path):
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))


# ── Rangement de chaque base ─────────────────────────────────────────────────────
def ranger_idmt(archive: Path, brut: Path, tmp: Path):
    print('extraction IDMT…', flush=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp / 'idmt')
    annot = trouver(tmp / 'idmt', 'idmt_traffic_all.txt', dossier=False)
    racine = annot.parent.parent                         # .../IDMT_Traffic/annotation/idmt_traffic_all.txt
    if not (racine / 'audio').is_dir():
        raise FileNotFoundError(f'dossier audio IDMT absent à côté de {annot.parent}')
    deplacer(racine, brut / 'IDMT_Traffic')


def ranger_us8k(archive: Path, brut: Path):
    """Extraction sélective : métadonnées + les 5 classes utiles (environ la moitié de la base)."""
    print('extraction UrbanSound8K (5 classes utiles)…', flush=True)
    dest = brut / 'UrbanSound8K'
    if dest.exists():
        shutil.rmtree(dest)
    n = 0
    with tarfile.open(archive, 'r:gz') as t:
        for m in t:
            parties = Path(m.name).parts
            if 'UrbanSound8K' not in parties or not m.isfile():
                continue
            rel = Path(*parties[parties.index('UrbanSound8K') + 1:])
            if rel.parts[0] == 'metadata':
                garder = True
            elif rel.parts[0] == 'audio' and rel.suffix.lower() == '.wav':
                morceaux = rel.stem.split('-')
                garder = len(morceaux) == 4 and morceaux[1].isdigit() and int(morceaux[1]) in US8K_CLASSES_UTILES
            else:
                garder = False
            if garder:
                cible = dest / rel
                cible.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as f, open(cible, 'wb') as o:
                    shutil.copyfileobj(f, o)
                n += rel.suffix.lower() == '.wav'
    if not (dest / 'metadata' / 'UrbanSound8K.csv').exists():
        raise FileNotFoundError('metadata/UrbanSound8K.csv absent de l\'archive')
    print(f'  {n} fichiers audio gardés')


def fichiers_melaudis() -> list[dict]:
    req = urllib.request.Request(MELAUDIS_API, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        art = json.load(r)
    return [{'nom': f['name'], 'url': f['download_url'], 'md5': f.get('computed_md5') or None,
             'taille': f.get('size')} for f in art['files']]


def ranger_melaudis(archives: list[Path], brut: Path, tmp: Path):
    """Extrait toutes les archives Figshare, puis repère MELAUDIS_BG et MELAUDIS_Vehicles."""
    zone = tmp / 'melaudis'
    for a in archives:
        print(f'extraction {a.name}…', flush=True)
        cible = zone / f'_archive_{a.stem}'               # préfixe : ne pas confondre avec MELAUDIS_BG/
        if zipfile.is_zipfile(a):
            with zipfile.ZipFile(a) as z:
                z.extractall(cible)
        elif tarfile.is_tarfile(a):
            with tarfile.open(a) as t:
                t.extractall(cible, filter='data')
        else:                                            # fichier isolé : copié tel quel
            (zone / 'fichiers').mkdir(parents=True, exist_ok=True)
            shutil.copy(a, zone / 'fichiers' / a.name)
    for nom in ('MELAUDIS_BG', 'MELAUDIS_Vehicles'):
        deplacer(trouver(zone, nom), brut / nom)


def nettoyer(args, archives: list[Path], tmp: Path):
    """Libère le disque au fur et à mesure : zone d'extraction, et archives si demandé."""
    shutil.rmtree(tmp, ignore_errors=True)
    if args.supprimer_archives and not args.hors_ligne:
        for a in archives:
            a.unlink(missing_ok=True)


# ── Programme ────────────────────────────────────────────────────────────────────
def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--archives', type=Path, required=True, help='où stocker les archives téléchargées')
    a.add_argument('--brut', type=Path, required=True, help='où ranger les bases extraites')
    a.add_argument('--bases', nargs='+', default=['idmt', 'us8k', 'melaudis'],
                   choices=['idmt', 'us8k', 'melaudis'])
    a.add_argument('--hors-ligne', action='store_true',
                   help='ne rien télécharger : utiliser les archives déjà présentes (test)')
    a.add_argument('--supprimer-archives', action='store_true')
    args = a.parse_args(argv)
    tmp = args.archives / '_extraction'

    if 'idmt' in args.bases:
        arc = args.archives / IDMT[1]
        if not args.hors_ligne:
            telecharger(IDMT[0], arc, IDMT[2])
        ranger_idmt(arc, args.brut, tmp)
        nettoyer(args, [arc], tmp)
    if 'us8k' in args.bases:
        arc = args.archives / US8K[1]
        if not args.hors_ligne:
            telecharger(US8K[0], arc, US8K[2])
        ranger_us8k(arc, args.brut)
        nettoyer(args, [arc], tmp)
    if 'melaudis' in args.bases:
        if args.hors_ligne:
            arcs = sorted((args.archives / 'melaudis').glob('*'))
        else:
            fichiers = fichiers_melaudis()
            print('Melaudis sur Figshare :', [(f['nom'], f['taille']) for f in fichiers])
            arcs = [telecharger(f['url'], args.archives / 'melaudis' / f['nom'], f['md5']) for f in fichiers]
        ranger_melaudis(arcs, args.brut, tmp)
        nettoyer(args, arcs, tmp)

    print('\nBases rangées dans', args.brut, ':', sorted(p.name for p in args.brut.iterdir()))


if __name__ == '__main__':
    main()
