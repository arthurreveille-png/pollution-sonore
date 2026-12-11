"""Lecture audio et spectrogramme log-mel."""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from . import config as C


def charger(path: str | Path, sr: int = C.SR) -> np.ndarray:
    """Fichier audio -> signal mono float32 à `sr` Hz.

    soundfile lit WAV/FLAC quelle que soit la profondeur (8 à 32 bits, entier ou flottant) ;
    librosa sert de secours pour les fichiers qu'il ne sait pas lire. Le format réel de chaque
    base est audité à l'étape 2 (B5, B6).
    """
    try:
        y, sr0 = sf.read(str(path), dtype='float32', always_2d=True)
        # B6 : premier canal, pas la moyenne. L'audit (11/12) montre que les deux micros d'IDMT et de
        # Melaudis sont décalés d'environ 0,4 ms : leur moyenne crée des annulations vers 1,1-1,3 kHz
        # (-3,6 à -4,4 dB dans les médiums). Le capteur de terrain n'a d'ailleurs qu'un micro.
        y = y[:, 0]
    except RuntimeError:
        y, sr0 = librosa.load(str(path), sr=None, mono=False)
        y = y[0] if y.ndim == 2 else y
    if sr0 != sr:
        y = librosa.resample(y, orig_sr=sr0, target_sr=sr)
    return y.astype(np.float32)


def fenetre_la_plus_forte(y: np.ndarray, n: int = C.N_ECH) -> np.ndarray | None:
    """Les `n` échantillons consécutifs les plus énergétiques, sans aucun silence ajouté (B4).

    - Clip plus long : on garde la fenêtre de `n` échantillons d'énergie maximale.
    - Clip plus court de moins de TOLERANCE_S (ex. 1,99998 s) : complété par quelques zéros.
    - Clip nettement plus court : None (écarté plutôt que rempli de silence).
    """
    debut = debut_fenetre(y, n)
    if debut is None:
        return None
    if len(y) <= n:
        return np.pad(y, (0, n - len(y)))
    return y[debut:debut + n]


def debut_fenetre(y: np.ndarray, n: int = C.N_ECH, sr: int = C.SR) -> int | None:
    """Indice de début de la fenêtre retenue par `fenetre_la_plus_forte` (0 si le clip est complété),
    None si le clip est écarté. Sert aussi à découper EXACTEMENT le même passage pour YAMNet."""
    manque = n - len(y)
    if manque > int(C.TOLERANCE_S * sr):
        return None
    if manque >= 0:
        return 0
    e = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    return int(np.argmax(e[n:] - e[:-n]))


def logmel(y: np.ndarray) -> np.ndarray:
    """Log-mel en dB rapporté au maximum du clip (inchangé, sauf la durée) -> (64, 87)."""
    S = librosa.feature.melspectrogram(y=y, sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP,
                                       n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX, power=2.0)
    return librosa.power_to_db(S, ref=np.max, top_db=C.TOP_DB).astype(np.float32)


def niveau_dbfs(y: np.ndarray) -> float:
    """Niveau RMS en dBFS : RELATIF au micro, pas un niveau sonore en dB(A) (E6)."""
    return float(20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12))
