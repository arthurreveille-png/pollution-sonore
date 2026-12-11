"""YAMNet (Google) réécrit en PyTorch, avec ses poids d'origine, puis modifié pour notre tâche.

Pourquoi PyTorch : TensorFlow n'utilise plus les cartes NVIDIA sous Windows (depuis la version 2.11).
L'architecture est celle de YAMNet (MobileNet v1, 14 couches) ; ses poids viennent de `yamnet.h5`
(Google). L'équivalence avec la version TensorFlow est vérifiée par tests/test_yamnet_portage.py.

Modifications pour le projet (décidées le 07/12, voir README) :
  - frontal : 50-7 800 Hz, fenêtre 64 ms, 2 s d'un coup (frontal.py) ;
  - spectrogramme ramené à son maximum, plancher -80 dB (comme le CNN) ;
  - sortie : nos 10 classes (softmax) au lieu des 521 classes AudioSet (sigmoïdes).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# (type, stride, filtres) — identique à _YAMNET_LAYER_DEFS de Google
COUCHES = [('conv', 2, 32), ('sep', 1, 64), ('sep', 2, 128), ('sep', 1, 128), ('sep', 2, 256),
           ('sep', 1, 256), ('sep', 2, 512), ('sep', 1, 512), ('sep', 1, 512), ('sep', 1, 512),
           ('sep', 1, 512), ('sep', 1, 512), ('sep', 2, 1024), ('sep', 1, 1024)]
EPS_BN = 1e-4                       # batchnorm_epsilon de YAMNet
MOMENTUM_BN = 0.1                   # = momentum 0,9 de Keras : 0,99 (défaut YAMNet) s'adaptait trop
                                    #   lentement à notre nouvelle entrée (constaté le 07/12)
PLANCHER = -math.log(1e4)           # -80 dB sur l'amplitude


class ConvSame(nn.Conv2d):
    """Convolution avec le remplissage « same » de TensorFlow (asymétrique si nécessaire), pour que
    les poids de Google voient exactement les mêmes voisinages qu'à leur entraînement."""

    def forward(self, x):
        pads = []
        for taille, k, s in zip(x.shape[:1:-1], self.kernel_size[::-1], self.stride[::-1]):
            sortie = math.ceil(taille / s)
            total = max((sortie - 1) * s + k - taille, 0)
            pads += [total // 2, total - total // 2]
        return super().forward(F.pad(x, pads))


def bn(c):
    return nn.BatchNorm2d(c, eps=EPS_BN, momentum=MOMENTUM_BN)


class Bloc(nn.Module):
    def __init__(self, nom, type_, stride, entree, sortie):
        super().__init__()
        self.nom, self.type_ = nom, type_
        if type_ == 'conv':
            self.conv = ConvSame(entree, sortie, 3, stride, bias=False)
            self.bn = bn(sortie)
        else:
            self.dw = ConvSame(entree, entree, 3, stride, groups=entree, bias=False)
            self.bn_dw = bn(entree)
            self.pw = nn.Conv2d(entree, sortie, 1, bias=False)
            self.bn_pw = bn(sortie)

    def forward(self, x):
        if self.type_ == 'conv':
            return F.relu(self.bn(self.conv(x)))
        return F.relu(self.bn_pw(self.pw(F.relu(self.bn_dw(self.dw(x))))))


class YAMNetModifie(nn.Module):
    """Entrée : log-mel brut (B, trames, 64) -> logits (B, n_classes)."""

    def __init__(self, n_classes: int = 10, dropout: float = 0.3, normaliser: bool = True):
        super().__init__()
        self.normaliser = normaliser
        blocs, entree = [], 1
        for i, (t, s, n) in enumerate(COUCHES):
            blocs.append(Bloc(f'layer{i + 1}', t, s, entree, n))
            entree = n
        self.blocs = nn.Sequential(*blocs)
        self.dropout = nn.Dropout(dropout)
        self.sortie = nn.Linear(1024, n_classes)

    def embedding(self, logmel: torch.Tensor) -> torch.Tensor:
        x = logmel
        if self.normaliser:     # ramené au maximum du clip, plancher -80 dB (insensible au gain du micro)
            x = torch.clamp(x - x.amax(dim=(1, 2), keepdim=True), min=PLANCHER)
        x = self.blocs(x.unsqueeze(1))                # (B, 1, trames, 64), comme le Reshape de Keras
        return x.mean(dim=(2, 3))                     # GlobalAveragePooling2D -> (B, 1024)

    def forward(self, logmel):
        return self.sortie(self.dropout(self.embedding(logmel)))

    # ── Poids de Google ────────────────────────────────────────────────────────
    def charger_poids_google(self, h5: str | Path, verbose: bool = True) -> int:
        """Charge les 14 couches de convolution depuis yamnet.h5 (format Keras). Retourne le nombre
        de tenseurs chargés. La couche de sortie (521 classes AudioSet) n'est pas reprise."""
        import h5py
        with h5py.File(h5, 'r') as f:
            noms = []
            f.visititems(lambda n, o: noms.append(n) if isinstance(o, h5py.Dataset) else None)

            def lire(fin):
                c = [n for n in noms if n.endswith(fin)]
                if len(c) != 1:
                    raise KeyError(f'{fin} : {len(c)} correspondance(s) dans {h5}')
                return torch.from_numpy(np.array(f[c[0]]))

            n = 0
            for b in self.blocs:
                paires = ([('conv', b.conv, 'kernel', (3, 2, 0, 1)), ('conv/bn', b.bn, None, None)]
                          if b.type_ == 'conv' else
                          [('depthwise_conv', b.dw, 'depthwise_kernel', (2, 3, 0, 1)),
                           ('depthwise_conv/bn', b.bn_dw, None, None),
                           ('pointwise_conv', b.pw, 'kernel', (3, 2, 0, 1)),
                           ('pointwise_conv/bn', b.bn_pw, None, None)])
                for chemin, mod, poids, ordre in paires:
                    base = f'{b.nom}/{chemin}'
                    with torch.no_grad():
                        if poids:                     # Keras (h, l, entrée, sortie) -> PyTorch (sortie, entrée, h, l)
                            mod.weight.copy_(lire(f'{base}/{poids}:0').permute(*ordre))
                            n += 1
                        else:                         # BatchNorm sans gamma (scale=False) : gamma = 1
                            mod.weight.fill_(1.0)
                            mod.bias.copy_(lire(f'{base}/beta:0'))
                            mod.running_mean.copy_(lire(f'{base}/moving_mean:0'))
                            mod.running_var.copy_(lire(f'{base}/moving_variance:0'))
                            n += 3
        if verbose:
            print(f'Poids de Google chargés : {n} tenseurs (14 couches de convolution)')
        return n

    def tete_audioset(self, h5: str | Path) -> nn.Linear:
        """Couche de sortie d'origine (521 classes), seulement pour vérifier le portage."""
        import h5py
        with h5py.File(h5, 'r') as f:
            noms = []
            f.visititems(lambda n, o: noms.append(n) if isinstance(o, h5py.Dataset) else None)
            k = [n for n in noms if n.startswith('dense') and n.endswith('kernel:0')][0]
            b = [n for n in noms if n.startswith('dense') and n.endswith('bias:0')][0]
            lin = nn.Linear(1024, 521)
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(np.array(f[k])).T)
                lin.bias.copy_(torch.from_numpy(np.array(f[b])))
        return lin
