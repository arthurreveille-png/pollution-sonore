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

Les téléchargements reprennent là où ils s'étaient arrêtés, réessaient si le serveur limite (429, 5xx), essaient plusieurs adresses Zenodo et sont contrôlés par MD5.
Avec --supprimer-archives, chaque archive est supprimée dès qu'elle est extraite (pic de disque ~25 Go).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

def _zenodo(record: str, nom: str) -> list[str]:
    """Plusieurs adresses officielles du même fichier Zenodo, essayées dans l'ordre."""
    return [f'https://zenodo.org/records/{record}/files/{nom}?download=1',
            f'https://zenodo.org/api/records/{record}/files/{nom}/content',
            f'https://zenodo.org/record/{record}/files/{nom}']


IDMT = (_zenodo('7551553', 'IDMT_Traffic.zip'), 'IDMT_Traffic.zip', '7ca2311ca32203aec5074a5fe933e343')
US8K = (_zenodo('1203745', 'UrbanSound8K.tar.gz'), 'UrbanSound8K.tar.gz', '9aa69802bbf37fb986f71ec1483a196e')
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


def _une_tentative(url: str, dest: Path) -> None:
    """Télécharge `url` dans `dest`, en reprenant un fichier partiel si le serveur le permet."""
    deja = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (pollution-sonore, projet étudiant)'})
    if deja:
        req.add_header('Range', f'bytes={deja}-')
    try:
        r = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code == 416 and deja:                       # rien à reprendre : fichier déjà complet
            return
        raise
    with r:
        mode = 'ab' if (deja and r.status == 206) else 'wb'   # 200 = le serveur repart du début
        total = r.headers.get('Content-Length')
        total = int(total) + (deja if mode == 'ab' else 0) if total else None
        fait, prochain = (deja if mode == 'ab' else 0), 0
        with open(dest, mode) as f:
            while bloc := r.read(1 << 22):
                f.write(bloc)
                fait += len(bloc)
                if fait >= prochain:
                    print(f'  {fait / 1e9:.1f} Go' + (f' / {total / 1e9:.1f} Go' if total else ''), flush=True)
                    prochain = fait + 500_000_000
    if total and fait < total:                           # connexion coupée : on garde le partiel et on reprend
        raise ConnectionError(f'transfert interrompu à {fait / 1e9:.2f} Go sur {total / 1e9:.2f} Go')


def telecharger(urls: str | list[str], dest: Path, md5_attendu: str | None = None, essais: int = 5):
    """Télécharge avec reprise, nouvelles tentatives et contrôle MD5.

    Pour chaque adresse : jusqu'à `essais` tentatives ; attente croissante si le serveur limite (429)
    ou est en difficulté (5xx) ; adresse suivante si refus définitif (403, 404). Le code HTTP est
    toujours affiché, pour savoir ce qui bloque."""
    urls = [urls] if isinstance(urls, str) else urls
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and md5_attendu and md5(dest) == md5_attendu:
        print(f'déjà présent et intègre : {dest.name}')
        return dest
    erreurs = []
    for url in urls:
        for k in range(essais):
            print(f'téléchargement : {dest.name} (adresse {urls.index(url) + 1}/{len(urls)}, essai {k + 1})', flush=True)
            try:
                _une_tentative(url, dest)
            except urllib.error.HTTPError as e:
                erreurs.append(f'HTTP {e.code} {e.reason} <- {url}')
                print(f'  refus du serveur : HTTP {e.code} {e.reason}', flush=True)
                if e.code == 429 or e.code >= 500:
                    attente = int(e.headers.get('Retry-After') or 0) or 30 * 2 ** k
                    print(f'  nouvel essai dans {attente} s', flush=True)
                    time.sleep(attente)
                    continue
                break                                       # 403, 404… : adresse suivante
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                erreurs.append(f'{type(e).__name__}: {e} <- {url}')
                print(f'  coupure réseau ({e}) : reprise dans 20 s', flush=True)
                time.sleep(20)
                continue
            if not md5_attendu or md5(dest) == md5_attendu:
                if md5_attendu:
                    print(f'  MD5 vérifié : {dest.name}')
                return dest
            print('  fichier corrompu (MD5 différent) : suppression et nouvel essai', flush=True)
            dest.unlink()
    raise RuntimeError(f'Impossible de télécharger {dest.name}. Erreurs :\n  ' + '\n  '.join(erreurs[-6:]))


def cle(nom: str) -> str:
    """Nom normalisé : « MELAUDIS_ BG », « Melaudis-BG » et « _archive_MELAUDIS_BG » -> « melaudisbg »."""
    return re.sub(r'[^a-z0-9]', '', nom.lower().removeprefix('_archive_'))


def trouver(racine: Path, nom: str, dossier: bool = True) -> Path:
    """Premier dossier (ou fichier) dont le nom normalisé est celui de `nom`, à n'importe quelle profondeur.
    Un dossier qui ne contient qu'un sous-dossier du même nom (archive « emballée ») est traversé."""
    k = cle(nom)
    for p in sorted((q for q in racine.rglob('*') if cle(q.name) == k), key=lambda p: len(p.parts)):
        if p.is_dir() == dossier:
            while dossier and not any(p.glob('*.wav')):
                sous = [q for q in p.iterdir() if q.is_dir()]
                if len(sous) == 1 and cle(sous[0].name) == k:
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


def outils_rar() -> list[list[str]]:
    """Commandes capables d'extraire un RAR, par ordre de préférence :
    tar de Windows 10/11 (bsdtar), bsdtar sous Linux/macOS, 7-Zip, unrar."""
    cmds = []
    for t in ('tar', 'bsdtar'):
        exe = shutil.which(t)
        if exe:
            v = subprocess.run([exe, '--version'], capture_output=True, text=True).stdout
            if 'bsdtar' in v or 'libarchive' in v:            # le tar GNU de Linux ne lit pas le RAR
                cmds.append([exe, '-xf', '{archive}', '-C', '{cible}'])
    for exe in (shutil.which('7z'), shutil.which('7za'), r'C:\Program Files\7-Zip\7z.exe',
                r'C:\Program Files (x86)\7-Zip\7z.exe'):
        if exe and Path(exe).exists():
            cmds.append([exe, 'x', '-y', '-o{cible}', '{archive}'])
    if shutil.which('unrar'):
        cmds.append([shutil.which('unrar'), 'x', '-o+', '{archive}', '{cible}' + os.sep])
    return cmds


def est_rar(archive: Path) -> bool:
    """Extension .rar ou signature « Rar! » en tête de fichier (seuls les 4 premiers octets sont lus)."""
    with open(archive, 'rb') as f:
        return archive.suffix.lower() == '.rar' or f.read(4) == b'Rar!'


def extraire_rar(archive: Path, cible: Path):
    cible.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LANG='C.UTF-8', LC_ALL='C.UTF-8')    # noms de fichiers non ASCII (Linux)
    erreurs = []
    for modele in outils_rar():
        cmd = [m.replace('{archive}', str(archive)).replace('{cible}', str(cible)) for m in modele]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode == 0 and any(cible.rglob('*')):
            print(f'  extrait avec {Path(cmd[0]).name}')
            return
        erreurs.append(f'{Path(cmd[0]).name} : {(r.stderr or r.stdout).strip()[-300:]}')
        shutil.rmtree(cible, ignore_errors=True)
        cible.mkdir(parents=True)
    raise RuntimeError(
        f'Impossible d\'extraire {archive.name} (archive RAR).\n'
        + ('  ' + '\n  '.join(erreurs) + '\n' if erreurs else '  Aucun outil RAR trouvé.\n')
        + '  Installez 7-Zip (Windows : « winget install 7zip.7zip »), puis relancez avec --bases melaudis.')


def ranger_melaudis(archives: list[Path], brut: Path, tmp: Path):
    """Extrait toutes les archives Figshare, puis repère MELAUDIS_BG et MELAUDIS_Vehicles."""
    zone = tmp / 'melaudis'
    for a in archives:
        print(f'extraction {a.name}…', flush=True)
        cible = zone / f'_archive_{a.stem}'               # préfixe : ne pas confondre avec MELAUDIS_BG/
        if est_rar(a):
            extraire_rar(a, cible)
        elif zipfile.is_zipfile(a):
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
