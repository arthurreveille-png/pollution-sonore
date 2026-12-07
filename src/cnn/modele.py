"""Jeu de données, architecture et module d'entraînement.

L'architecture et la recette d'entraînement sont celles de l'ancien groupe (NB 05). Seules changent :
la normalisation par bande (C1), la taille d'entrée 64 x 87 (B4) et le critère unique val_loss (D1,
dans entrainer.py).
"""
from __future__ import annotations

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from . import config as C


class SpectroDataset(Dataset):
    """Log-mel (64, 87) -> tenseur (1, 64, 87) normalisé par bande, SpecAugment en option."""

    def __init__(self, chemins, labels, moyenne, ecart_type, augmenter=False):
        self.chemins, self.labels = list(chemins), list(labels)
        self.moy = torch.as_tensor(moyenne, dtype=torch.float32)[None, :, None]     # (1, 64, 1)
        self.ect = torch.as_tensor(ecart_type, dtype=torch.float32)[None, :, None]
        self.augmenter = augmenter

    def __len__(self):
        return len(self.chemins)

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.chemins[i]))[None]                        # (1, 64, 87)
        x = (x - self.moy) / (self.ect + 1e-6)                                       # C1 : par bande
        if self.augmenter:
            x = self._masque(x, C.MASQUE_TEMPS_MAX, dim=2)
            x = self._masque(x, C.MASQUE_FREQ_MAX, dim=1)
        return x, torch.tensor(self.labels[i], dtype=torch.long)

    @staticmethod
    def _masque(x, largeur_max, dim):
        """SpecAugment inchangé : un bloc mis à 0 (= la moyenne, après normalisation)."""
        taille = x.shape[dim]
        t = torch.randint(0, largeur_max, (1,)).item()
        t0 = torch.randint(0, max(1, taille - t), (1,)).item()
        if dim == 2:
            x[:, :, t0:t0 + t] = 0.0
        else:
            x[:, t0:t0 + t, :] = 0.0
        return x


class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm -> ReLU -> MaxPool (inchangé)."""

    def __init__(self, entree, sortie, pool=(2, 2)):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(entree, sortie, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(sortie), nn.ReLU(inplace=True), nn.MaxPool2d(pool))

    def forward(self, x):
        return self.block(x)


class AudioCNN(nn.Module):
    """CNN de l'ancien groupe, inchangé (767 722 paramètres).
    Entrée (B, 1, 64, 87) -> (32, 32, 43) -> (64, 16, 21) -> (128, 8, 10) -> (128, 4, 5) -> (128, 4, 4)."""

    def __init__(self, n_classes=len(C.CLASSES), dropout=C.DROPOUT):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32), ConvBlock(32, 64), ConvBlock(64, 128), ConvBlock(128, 128),
            nn.AdaptiveAvgPool2d((4, 4)))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class AudioClassifier(pl.LightningModule):
    """Perte pondérée, Adam, ReduceLROnPlateau sur val_loss (inchangé)."""

    def __init__(self, n_classes=len(C.CLASSES), poids_classes=None, lr=C.LR, dropout=C.DROPOUT):
        super().__init__()
        self.save_hyperparameters(ignore=['poids_classes'])
        self.model = AudioCNN(n_classes, dropout)
        # Toujours un vecteur de poids (1 par défaut) : le modèle sauvegardé a ainsi la même structure
        # à l'entraînement et à l'inférence, ce qu'exige le chargement strict (E5).
        if poids_classes is None:
            poids_classes = torch.ones(n_classes)
        self.critere = nn.CrossEntropyLoss(weight=poids_classes)
        self.lr = lr

    def forward(self, x):
        return self.model(x)

    def _etape(self, lot, nom):
        x, y = lot
        logits = self(x)
        perte = self.critere(logits, y)
        self.log(f'{nom}_loss', perte, on_epoch=True, on_step=False, prog_bar=True)
        self.log(f'{nom}_acc', (logits.argmax(1) == y).float().mean(), on_epoch=True, on_step=False, prog_bar=True)
        return perte

    def training_step(self, lot, _):
        return self._etape(lot, 'train')

    def validation_step(self, lot, _):
        return self._etape(lot, 'val')

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=C.WEIGHT_DECAY)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=C.FACTEUR_LR,
                                                         patience=C.PATIENCE_LR)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'monitor': 'val_loss'}}
