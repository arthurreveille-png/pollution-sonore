# Erreurs suspectées dans l'ancien CNN (étape 1)

**Statut : liste préliminaire, à confirmer.** Elle vient d'une première lecture du code de
`reference/ancien_groupe/`. Chaque point doit être vérifié (preuve dans le code ou sur les données),
puis classé : confirmé, infirmé ou sans impact. Seules les erreurs confirmées seront corrigées.

Légende de l'impact estimé : **élevé** (fausse les résultats), **moyen** (dégrade le modèle),
**faible** (incohérence, documentation).

## A. Découpage des données (fuite entre entraînement et test)

| # | Constat | Où | Impact |
|---|---|---|---|
| A1 | Le découpage se fait par `file_id` = nom du fichier. Dans IDMT-Traffic, un même passage est enregistré par deux paires de micros (fichiers `_SE_CH34` et `_ME_CH12`) : ils ont deux `file_id` différents et peuvent tomber l'un en entraînement, l'autre en test. | NB 02 §2a, NB 04 §2 | élevé |
| A2 | UrbanSound8K : chaque extrait (« slice ») a son propre `file_id`, mais plusieurs extraits viennent du même enregistrement Freesound (même `fsID`). Ils peuvent être répartis entre entraînement et test. | NB 02 §2d, NB 04 §2 | élevé |
| A3 | `us8k_filtered` est déjà découpé en train/val/test, mais ce découpage est ignoré : tout est fusionné, puis redécoupé au hasard en NB 04. | NB 02 §2d, NB 04 | moyen |
| A4 | Conséquence de A1 et A2 : le score annoncé (89,8 % sur le test) est probablement surestimé. À recalculer avec un découpage propre. | NB 05 §7 | élevé |

## B. Préparation des segments

| # | Constat | Où | Impact |
|---|---|---|---|
| B1 | Le README et l'en-tête du NB 02 annoncent un découpage des longs fonds sonores Melaudis par fenêtre glissante, mais le code n'en garde que **les 5 s centrales** (`center_pad_or_trim`). Le reste des enregistrements est perdu. | NB 02 §3 | moyen |
| B2 | Fichiers Melaudis à plusieurs véhicules (ex. `2V-TramCar`) : la classe retenue est la première trouvée dans l'ordre `Truck, Tram, Car, Bus, MC…`, et non le véhicule dominant. Étiquettes bruitées. | NB 02 §2c | moyen |
| B3 | Les vélos (`Bic`) de Melaudis sont étiquetés « fond sonore » (BG). Choix discutable, à décider explicitement. | NB 02 §2c | faible |
| B4 | Les événements courts (~2 s) sont complétés à 5 s par du **silence numérique parfait** (zéros). Sur le terrain, ce silence n'existe jamais : écart de domaine, le modèle peut apprendre « bords silencieux = événement ». | NB 02 §1 | moyen |
| B5 | Formats audio hétérogènes (fréquence, canaux, profondeur) non audités ; conversion mono par moyenne des canaux sans vérification. | NB 01, NB 02 | à vérifier (étape 2) |

## C. Caractéristiques et normalisation

| # | Constat | Où | Impact |
|---|---|---|---|
| C1 | La normalisation (moyenne, écart-type) est calculée **par case** (64 bandes × 216 trames) et non par bande de fréquence. Le modèle dépend alors de la position de l'événement dans le temps, et les zones de padding (variance quasi nulle) peuvent être amplifiées. | NB 04 §3 | moyen |
| C2 | Le PCEN est calculé (temps et disque) mais n'est jamais utilisé. | NB 03 | faible |

## D. Entraînement et évaluation

| # | Constat | Où | Impact |
|---|---|---|---|
| D1 | L'arrêt anticipé surveille `val_loss`, mais le checkpoint conservé est choisi sur `val_acc` : le modèle sauvegardé n'est pas forcément celui de la meilleure perte. | NB 05 §5 | faible |
| D2 | Noms de checkpoint incohérents : `logmel_best-v1.ckpt` (README), `logmel_best.ckpt` (NB 06, 08), `logmel_best-v3.ckpt` (sortie du NB 05). | README, NB 05, 06, 08 | faible |
| D3 | Le README annonce environ 2 M de paramètres, une fenêtre de 2 s avec un pas de 0,5 s et `n_fft = 2048` ; le code utilise 768 k paramètres, une fenêtre de 5 s avec un pas de 1 s et `n_fft = 1024`. | README | faible |

## E. Inférence sur les enregistrements 24 h (NB 06)

| # | Constat | Où | Impact |
|---|---|---|---|
| E1 | Les sous-fenêtres de 1 s (klaxon, sirène) sont complétées **à droite** jusqu'à 216 trames avec la valeur minimale, alors qu'à l'entraînement l'événement est **centré** dans des zéros. Entrée différente de l'entraînement. | NB 06 §2b | moyen |
| E2 | Augmentation à l'inférence (décalage de hauteur, étirement) jamais utilisée à l'entraînement, pondérée 70/30 de façon arbitraire. | NB 06 §2b | moyen |
| E3 | Seuils de confiance par classe (0,42 à 0,50) réglés à la main, sans validation. | NB 06 §0 | moyen |
| E4 | La classe Tram est entraînée puis masquée à l'inférence (absente du site). Cohérent pour le site, mais le modèle a appris à répartir des probabilités sur une classe inutile. | NB 06 §0 | faible |
| E5 | Les niveaux sont en dBFS (relatifs au micro, non calibrés), présentés comme des niveaux sonores. | NB 06 | faible (présentation) |

## Hors périmètre de l'étape 1 (ajouts, pour plus tard)
- Niveau sonore absolu en entrée (nécessite un micro calibré).
- Autres représentations (PCEN), autres architectures.
- Plusieurs étiquettes par fenêtre (véhicules simultanés).
