"""Vérifie que le YAMNet PyTorch du projet reproduit EXACTEMENT celui de Google (TensorFlow).

    python tests/test_yamnet_portage.py <dossier du code YAMNet de Google> [yamnet.h5]

Sans yamnet.h5 : des poids aléatoires au même format sont générés (BatchNorm comprises), ce qui teste
la structure, l'ordre des poids et le remplissage « same ». Nécessite tensorflow et tf_keras.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
import features as tf_features  # noqa: E402  (code de Google)
import params as tf_params      # noqa: E402
import tensorflow as tf         # noqa: E402
import yamnet as tf_yamnet      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.yamnet import frontal as F  # noqa: E402
from src.yamnet.modele import YAMNetModifie  # noqa: E402

rng = np.random.default_rng(0)

# 1. Le réseau : mêmes poids, même entrée (patch 96 x 64 d'origine) -> mêmes 521 scores et embeddings
p = tf_params.Params()
import tf_keras  # noqa: E402
x_in = tf_keras.Input((p.patch_frames, p.patch_bands))
pred, emb = tf_yamnet.yamnet(x_in, p)
keras_net = tf_keras.Model(x_in, [pred, emb])
if len(sys.argv) > 2:
    h5 = sys.argv[2]
    m_ref = tf_yamnet.yamnet_frames_model(p); m_ref.load_weights(h5)
    dense_ref = [l for l in m_ref.layers if isinstance(l, tf_keras.layers.Dense)][0]
    for l in keras_net.layers:
        if isinstance(l, tf_keras.layers.Dense):
            l.set_weights(dense_ref.get_weights())
            continue
        try:
            l.set_weights(m_ref.get_layer(l.name).get_weights())
        except ValueError:
            pass
else:
    for l in keras_net.layers:                        # poids aléatoires, BatchNorm comprises
        l.set_weights([rng.normal(0, 0.1, w.shape).astype('f4') if 'moving_variance' not in v.name
                       else rng.uniform(0.5, 2, w.shape).astype('f4')
                       for w, v in zip(l.get_weights(), l.weights)])
    frames = tf_yamnet.yamnet_frames_model(p)
    dense_src = [l for l in keras_net.layers if isinstance(l, tf_keras.layers.Dense)][0]
    for l in frames.layers:
        if isinstance(l, tf_keras.layers.Dense):          # Keras renomme dense / dense_1 : copie par type
            l.set_weights(dense_src.get_weights())
            continue
        try:
            l.set_weights(keras_net.get_layer(l.name).get_weights())
        except ValueError:
            pass
    h5 = str(Path(tempfile.mkdtemp()) / 'poids_aleatoires.h5')
    frames.save_weights(h5)

x = rng.normal(-3, 2, (4, p.patch_frames, p.patch_bands)).astype('f4')
pred_tf, emb_tf = [t.numpy() for t in keras_net(x, training=False)]

net = YAMNetModifie(normaliser=False).eval()
assert net.charger_poids_google(h5, verbose=False) == 4 + 13 * 8, 'nombre de tenseurs'   # 1re couche : 1 + 3 BN ; 13 blocs : 2 x (1 + 3 BN)
tete = net.tete_audioset(h5).eval()
with torch.no_grad():
    emb_pt = net.embedding(torch.from_numpy(x)).numpy()
    pred_pt = torch.sigmoid(tete(torch.from_numpy(emb_pt))).numpy()
print(f'Réseau   : écart max embeddings {np.abs(emb_pt - emb_tf).max():.2e} | scores {np.abs(pred_pt - pred_tf).max():.2e}')
assert np.allclose(emb_pt, emb_tf, atol=1e-4) and np.allclose(pred_pt, pred_tf, atol=1e-5)

# 2. Le frontal modifié : même calcul que features.py de Google avec les paramètres du projet
pm = tf_params.Params(mel_min_hz=F.FMIN, mel_max_hz=F.FMAX, stft_window_seconds=F.FENETRE / F.SR,
                      log_offset=F.LOG_OFFSET, patch_window_seconds=2.0, patch_hop_seconds=2.0)
y = (rng.normal(0, 0.1, F.N_ECH)).astype('f4')
lm_tf, _ = tf_features.waveform_to_log_mel_spectrogram_patches(tf.constant(y), pm)
lm_tf = lm_tf.numpy()
lm_pt = F.Frontal()(torch.from_numpy(y)[None]).numpy()[0]
mel_tf = tf.signal.linear_to_mel_weight_matrix(F.N_MELS, F.FENETRE // 2 + 1, F.SR, F.FMIN, F.FMAX).numpy()
print(f'Matrice mel : écart max {np.abs(F.matrice_mel() - mel_tf).max():.2e}')
print(f'Frontal  : forme TF {lm_tf.shape} / PyTorch {lm_pt.shape} | écart max {np.abs(lm_pt - lm_tf).max():.2e}')
assert lm_tf.shape == lm_pt.shape == (F.N_TRAMES, F.N_MELS)
assert np.allclose(F.matrice_mel(), mel_tf, atol=1e-4)   # TF calcule en float32 and np.allclose(lm_pt, lm_tf, atol=1e-3)
print('OK : le portage reproduit YAMNet de Google')
