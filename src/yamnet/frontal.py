"""Frontal de YAMNet (log-mel), réécrit en PyTorch, avec les modifications du projet.

Calcul identique à features.py de Google (tf.signal.stft, linear_to_mel_weight_matrix, log) ; seuls
les paramètres changent :

                      YAMNet d'origine     YAMNet modifié
  bande               125 - 7 500 Hz       50 - 7 800 Hz       (graves des moteurs)
  fenêtre STFT        25 ms (400 éch.)     64 ms (1 024 éch.)  (sinon : 15,6 Hz par case au lieu de 31,
                                                                les bandes sous 125 Hz seraient vides)
  pas                 10 ms                10 ms
  durée vue           0,96 s (96 trames)   2 s (194 trames)    (nos clips entiers)
  log                 log(mel + 0,001)     log(mel + 1e-6)     (dynamique de 80 dB après normalisation)
"""
from __future__ import annotations

import numpy as np
import torch

SR = 16000
FENETRE = 1024                      # 64 ms
PAS = 160                           # 10 ms
N_MELS = 64
FMIN, FMAX = 50.0, 7800.0
LOG_OFFSET = 1e-6
N_ECH = 32000                       # 2 s
N_TRAMES = 1 + (N_ECH - FENETRE) // PAS        # 194


def _hz_vers_mel(f):
    return 1127.0 * np.log1p(np.asarray(f, np.float64) / 700.0)    # échelle HTK, comme TensorFlow


def matrice_mel(n_mels=N_MELS, n_bins=FENETRE // 2 + 1, sr=SR, fmin=FMIN, fmax=FMAX) -> np.ndarray:
    """Réplique exacte de tf.signal.linear_to_mel_weight_matrix -> (n_bins, n_mels)."""
    freqs = np.linspace(0.0, sr / 2, n_bins)[1:]                  # TF ignore la case 0 (continu)
    mel = _hz_vers_mel(freqs)[:, None]
    bords = np.linspace(_hz_vers_mel(fmin), _hz_vers_mel(fmax), n_mels + 2)
    bas, centre, haut = bords[:-2], bords[1:-1], bords[2:]
    poids = np.maximum(0.0, np.minimum((mel - bas) / (centre - bas), (haut - mel) / (haut - centre)))
    return np.vstack([np.zeros((1, n_mels)), poids]).astype(np.float32)


class Frontal(torch.nn.Module):
    """Signal 16 kHz (B, N) dans [-1, 1] -> log-mel brut (B, trames, 64)."""

    def __init__(self):
        super().__init__()
        self.register_buffer('fenetre', torch.hann_window(FENETRE, periodic=True))
        self.register_buffer('mel', torch.from_numpy(matrice_mel()))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(y, n_fft=FENETRE, hop_length=PAS, win_length=FENETRE, window=self.fenetre,
                          center=False, return_complex=True).abs()      # (B, bins, trames)
        return torch.log(spec.transpose(1, 2) @ self.mel + LOG_OFFSET)
