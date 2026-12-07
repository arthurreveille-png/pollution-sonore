"""Paramètres du CNN corrigé.

Les valeurs reprennent celles de l'ancien groupe, sauf quand une correction l'impose ; chaque
écart renvoie au numéro de l'erreur dans docs/erreurs_ancien_cnn.md.
"""

# ── Classes (inchangées, Tram compris : voir E4) ────────────────────────────────
CLASSES = ['BG', 'MC', 'Car', 'Bus', 'Truck', 'Tram', 'Horn', 'Dog', 'Construction', 'Siren']
CLASS2IDX = {c: i for i, c in enumerate(CLASSES)}

# ── Audio ───────────────────────────────────────────────────────────────────────
SR = 22050                      # Hz, inchangé
DUREE_S = 2.0                   # B4 : 2 s sans aucun silence ajouté (avant : 2 s centrées dans 5 s)
N_ECH = int(SR * DUREE_S)       # 44 100 échantillons
TOLERANCE_S = 0.05              # un clip plus court de moins de 50 ms est complété ; au-delà, écarté (B4)

# ── Spectrogramme (inchangé, sauf la durée) ─────────────────────────────────────
N_FFT = 1024
HOP = 512
N_MELS = 64
FMIN, FMAX = 50, 8000
TOP_DB = 80.0                   # valeur par défaut de librosa, désormais explicite
N_TRAMES = 1 + N_ECH // HOP     # 87 trames (avant : 216)

# ── Données ─────────────────────────────────────────────────────────────────────
PLAFOND_PAR_CLASSE = 1000       # inchangé
PART_VAL, PART_TEST = 0.15, 0.15
SEED = 42

# ── Entraînement (inchangé) ─────────────────────────────────────────────────────
BATCH = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 50
PATIENCE_ARRET = 10
PATIENCE_LR, FACTEUR_LR = 5, 0.5
DROPOUT = 0.5
# SpecAugment : le masque en temps garde la même proportion qu'avant (30 trames sur 216 -> 12 sur 87)
MASQUE_TEMPS_MAX = round(30 * N_TRAMES / 216)
MASQUE_FREQ_MAX = 10

# ── Inférence ───────────────────────────────────────────────────────────────────
PAS_INFERENCE_S = 1.0           # fenêtres de 2 s tous les 1 s (avant : 5 s tous les 1 s)
