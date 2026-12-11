# Audit de l'ancien CNN (étape 1)

**Objet.** Recenser les erreurs du code de l'ancien groupe (`reference/ancien_groupe/`, notebooks 01 à 06)
avant de le ré-entraîner. On corrige les erreurs ; on n'ajoute aucune fonctionnalité.

**Méthode.** Lecture complète du code, et croisement avec les **sorties d'origine** des notebooks
(comptages, formats, journaux d'entraînement), qui permettent de chiffrer certaines erreurs sans avoir
les données. Les points qui ne peuvent être vérifiés qu'avec les fichiers audio sont marqués
« à vérifier (étape 2) ».

**Statuts.** ✅ confirmé · 🔍 à vérifier sur les données · ❌ infirmé · 📝 erreur de documentation seulement

**Impact.** **Élevé** : fausse les résultats annoncés. **Moyen** : dégrade le modèle ou son usage.
**Faible** : incohérence sans effet sur le modèle.

---

## Synthèse

| # | Erreur | Statut | Impact |
|---|---|---|---|
| A1 | Fuite IDMT : chaque passage existe en deux fichiers (deux micros), répartis au hasard | ✅ | **élevé** |
| A2 | Fuite UrbanSound8K : extraits d'un même enregistrement répartis au hasard | ✅ | **élevé** |
| A3 | Fuite des fonds sonores : fenêtres de 2 s voisines d'un même enregistrement séparées | ✅ | moyen |
| A4 | Le découpage d'UrbanSound8K fourni est ignoré | ✅ | faible (résolu par A2) |
| A5 | Mêmes sites d'enregistrement en entraînement et en test | ✅ | moyen (interprétation) |
| A6 | Le score de 89,8 % est mesuré sur un test qui fuit | ✅ | **élevé** |
| B1 | « Fenêtre glissante » sur les fonds Melaudis | 📝 | faible |
| B2 | Étiquette des fichiers Melaudis à plusieurs véhicules | ✅ | moyen |
| B3 | Vélos (et « sans véhicule ») étiquetés fond sonore | ✅ | faible (choix à acter) |
| B4 | La longueur du silence ajouté trahit la base d'origine (raccourci) | ✅ | **élevé** |
| B5 | Formats audio vérifiés sur 30 fichiers seulement par base | ✅ | 🔍 étape 2 |
| B6 | Passage stéréo → mono par moyenne des deux canaux | 🔍 | à mesurer |
| C1 | Normalisation case par case au lieu de bande par bande | ✅ | moyen |
| C2 | PCEN calculé mais jamais utilisé | ✅ | faible |
| D1 | Checkpoint choisi sur `val_acc`, arrêt anticipé sur `val_loss` | ✅ | faible |
| D2 | Le notebook 06 charge probablement un **autre modèle** que celui évalué | ✅ | **élevé** |
| D3 | Résumé d'entraînement lu dans le journal d'une autre exécution | ✅ | moyen |
| D4 | README en désaccord avec le code | 📝 | faible |
| E1 | Fenêtres de 1 s complétées à droite, pas centrées comme à l'entraînement | ✅ | moyen |
| E2 | Augmentation à l'inférence jamais validée | ✅ | moyen |
| E3 | Seuils de confiance réglés à la main | ✅ | moyen |
| E4 | Classe Tram entraînée puis masquée | ✅ | faible (choix à acter) |
| E5 | `strict=False` au chargement du modèle | ✅ | moyen |
| E6 | Niveaux en dBFS présentés comme des niveaux sonores | ✅ | faible |
| E7 | Heure des fichiers juste après minuit | 🔍 | faible |

---

## A. Découpage entraînement / validation / test

Le notebook 04 découpe par `file_id` (70/15/15, stratifié par classe et par base). Or `file_id` est
simplement **le nom du fichier** (`wav.stem`, NB 02). La sortie du NB 04 le montre :
`Total clips : 8125 / Unique file_ids : 8125`. Le découpage « par fichier » est donc en réalité un
**découpage clip par clip**, et l'assertion « No file-level leakage » ne vérifie rien.

### A1. IDMT-Traffic : chaque passage existe en deux exemplaires ✅ — élevé
- **Constat.** IDMT enregistre chaque passage simultanément avec deux paires de micros : un micro de
  mesure (`_SE_CH34`) et un micro MEMS (`_ME_CH12`). Les deux fichiers ont des noms différents, donc
  deux `file_id`, et peuvent tomber l'un en entraînement, l'autre en test.
- **Preuve.** Sortie NB 01 : 17 506 fichiers, dont 9 362 véhicules ≈ 2 × 4 681 passages. Dans le jeu
  plafonné, **tous** les deux-roues (430) et **tous** les bus (106) d'IDMT sont gardés, donc les deux
  jumeaux de chaque passage sont présents. Avec un tirage 70/15/15, un clip de test a environ 70 % de
  chances d'avoir son jumeau en entraînement.
- **Effet visible.** Deux-roues reconnus à 93 % au test, alors que c'est l'une des classes les plus
  rares : cohérent avec un modèle qui reconnaît des passages déjà vus.
- **Correction.** Identifiant d'enregistrement = nom IDMT sans la partie micro/canal
  (`_ME_CH12`, `_SE_CH34`), et découpage par cet identifiant.

### A2. UrbanSound8K : extraits d'un même enregistrement ✅ — élevé
- **Constat.** Les fichiers UrbanSound8K s'appellent `fsID-classID-occurrenceID-sliceID`
  (ex. `72567-1-4-1`) : plusieurs extraits viennent du même enregistrement Freesound (même `fsID`).
  Chacun a son propre `file_id`.
- **Preuve.** Code NB 02 §2d (`file_id = wav.stem`) et sortie NB 02 (`file_id = 72567-1-4-1`).
- **Correction.** Identifiant d'enregistrement = `fsID`.

### A3. Fonds sonores : fenêtres voisines d'un même enregistrement ✅ — moyen
- **Constat.** Les 5 792 fonds Melaudis sont des fenêtres de **2,0 s exactement** découpées dans des
  enregistrements continus (`BG_Fitzroy1_2024-02-09_13-0-4…`), de même que les 8 144 fonds IDMT. Deux
  fenêtres consécutives d'un même enregistrement peuvent être séparées entre entraînement et test.
- **Preuve.** Sortie NB 01 (durées toutes à 2,0 s, noms horodatés).
- **Correction.** Regrouper par enregistrement d'origine (site + date + heure pour Melaudis ; date,
  lieu et micro retirés pour IDMT). La clé exacte sera fixée en étape 2 sur les noms réels.

### A4. Le découpage UrbanSound8K fourni est ignoré ✅ — faible
- **Constat.** `us8k_filtered` est déjà rangé en `train/val/test`, mais NB 02 fusionne tout et NB 04
  redécoupe au hasard. On ignore d'ailleurs comment ce découpage avait été fait.
- **Correction.** Résolu par A2 : on refait nous-mêmes un découpage par `fsID`.

### A5. Mêmes sites en entraînement et en test ✅ — moyen (interprétation)
- **Constat.** Les vingt sites Melaudis et les lieux IDMT sont présents dans les trois parties. Le
  test mesure donc la performance **sur des sites déjà entendus**. Le NB 01 annonçait que la colonne
  `location` servirait au découpage, mais elle n'est jamais utilisée.
- **Correction.** À décider : découper par enregistrement (A1 à A3) ou, plus strict, par site.

### A6. Le score de 89,8 % n'est pas fiable ✅ — élevé
Conséquence de A1 à A3 : le score doit être recalculé avec un découpage propre.

---

## B. Préparation des segments (NB 01, NB 02)

### B1. « Fenêtre glissante » sur les fonds Melaudis 📝 — faible
Le README et l'en-tête du NB 02 parlent de longs enregistrements découpés par fenêtre glissante. En
réalité, les fonds Melaudis sont **déjà** des fichiers de 2 s (sortie NB 01), et le code se contente de
les compléter à 5 s. Le code est correct ; seule la documentation est fausse.

### B2. Fichiers Melaudis à plusieurs véhicules ✅ — moyen
- **Constat.** Le nom indique le nombre et le type de véhicules (`1V-Car`, `2V-CarTruck`…). Pour
  plusieurs véhicules, `parse_melaudis_label` garde le type qui apparaît **en premier** dans le nom
  (`2V-CarTruck` → Car, `2V-TruckCar` → Truck), et non le véhicule le plus bruyant. Le commentaire
  « longest first » ne correspond pas au code.
- **Correction.** À décider : ne garder que les fichiers à un seul véhicule (`1V-`), ou une règle
  explicite. Le nombre de fichiers concernés sera compté en étape 2.

### B3. Vélos et « sans véhicule » → fond sonore ✅ — faible
`Bic` (vélo) et `NoV` (aucun véhicule) deviennent BG (222 clips). Raisonnable pour `NoV` ; pour les
vélos, c'est un choix à acter : un vélo n'est pas du bruit motorisé, mais ce n'est pas du « fond ».

### B4. Le silence ajouté trahit la base d'origine ✅ — élevé
- **Constat.** Chaque clip est complété à 5 s par du **silence numérique** (des zéros), centré. Or :
  - IDMT et Melaudis (BG, MC, Car, Bus, Truck, Tram) durent **2,0 s** : 3 s de silence ;
  - UrbanSound8K (Horn, Dog, Construction, Siren) dure **3,8 s en moyenne** : environ 1 s de silence.
  
  La **largeur du silence suffit donc à séparer les deux familles de classes**, sans écouter le son :
  le modèle peut apprendre ce raccourci.
- **Preuve.** Durées en sortie du NB 01 ; statistiques de normalisation du NB 04 (moyenne minimale de
  −79,5 dB, c'est-à-dire les bords quasi toujours silencieux).
- **Conséquence sur le terrain.** Le NB 06 classe les 2 s les plus fortes, centrées dans du silence :
  tous les sons y ressemblent à des clips IDMT/Melaudis. Klaxons et sirènes y sont donc défavorisés, ce
  qui explique sans doute les rustines ajoutées pour ces deux classes (E1 à E3).
- **Correction.** À décider (voir questions) : donner à **tous** les clips le même format, de
  préférence celui utilisé à l'inférence (les 2 s les plus fortes, centrées).

### B5. Formats audio vérifiés sur un échantillon non représentatif ✅ — à traiter en étape 2
Le NB 01 ne sonde que les **30 premiers fichiers** de chaque base (`file_list[:n]`, ni tous, ni tirés
au hasard). Même ainsi, UrbanSound8K présente déjà deux fréquences (48 et 44,1 kHz), et cette base est
connue pour être hétérogène (fréquences, profondeurs de 8 à 32 bits, mono et stéréo). Audit complet en
étape 2.

### B6. Stéréo → mono par moyenne 🔍
IDMT et Melaudis sont en stéréo (deux micros). Moyenner deux micros espacés peut créer des
annulations à certaines fréquences (filtre en peigne). À mesurer en étape 2 (corrélation entre
canaux) ; si besoin, garder un seul canal.

---

## C. Caractéristiques et normalisation (NB 03, NB 04)

### C1. Normalisation case par case ✅ — moyen
- **Constat.** Moyenne et écart-type sont calculés pour chacune des 64 × 216 cases du spectrogramme,
  au lieu d'une valeur par bande de fréquence. La normalisation dépend alors de la position dans le
  temps : elle encode « où est d'habitude le silence » (voir B4).
- **Correction.** Une moyenne et un écart-type par bande mel (64 valeurs), calculés sur l'entraînement.

### C2. PCEN inutilisé ✅ — faible
450 Mo de fichiers et autant de temps de calcul pour une représentation jamais utilisée.
**Correction** : ne plus la calculer (elle pourra revenir plus tard, comme ajout).

---

## D. Entraînement et suivi (NB 05)

### D1. Deux critères différents ✅ — faible
L'arrêt anticipé surveille `val_loss`, mais le checkpoint gardé est celui du meilleur `val_acc`.
**Correction** : un seul critère, `val_loss`.

### D2. Le NB 06 analyse probablement un autre modèle ✅ — élevé
- **Constat.** Le dossier `checkpoints/` n'était pas vide (avertissement en sortie du NB 05) : le modèle
  évalué a été sauvé sous `logmel_best-v3.ckpt`. Le NB 06 (et le NB 08) chargent
  `logmel_best.ckpt`, c'est-à-dire **le modèle d'une exécution antérieure**.
- **Conséquence.** Les analyses 24 h n'ont vraisemblablement pas été produites avec le modèle dont on
  annonce le score.
- **Correction.** Un dossier par exécution, et le chemin du modèle évalué écrit explicitement dans la
  configuration.

### D3. Résumé lu dans le mauvais journal ✅ — moyen
Le résumé annonce « meilleure val_acc 0,899, époque 43 », mais le journal du checkpoint indique que la
meilleure `val_acc` de **cette** exécution est 0,878 (époque 33), et qu'aucune époque de 34 à 43 ne l'a
améliorée. Le résumé lit `logs/…/version_9/metrics.csv`, qui n'est donc pas le journal de l'exécution
en cours. **Correction** : lire le journal de l'exécution courante.

### D4. README en désaccord avec le code 📝 — faible
README : environ 2 M de paramètres, fenêtre 2 s / pas 0,5 s, `n_fft = 2048`. Code : 767 722
paramètres, fenêtre 5 s / pas 1 s, `n_fft = 1024`.

---

## E. Inférence sur les enregistrements 24 h (NB 06)

### E1. Fenêtres de 1 s mal mises en forme ✅ — moyen
Pour klaxon et sirène, des fenêtres de 1 s sont complétées **à droite** jusqu'à 216 trames avec la
valeur minimale, alors qu'à l'entraînement le son est **centré** dans des zéros. Le modèle reçoit une
entrée qu'il n'a jamais vue.

### E2. Augmentation à l'inférence non validée ✅ — moyen
Décalage de hauteur (±2 demi-tons) et étirement (×0,9 / ×1,1) appliqués à moto et sirène, mélangés à
70/30 : jamais utilisés à l'entraînement, jamais évalués.

### E3. Seuils réglés à la main ✅ — moyen
Seuils de 0,42 à 0,50 selon la classe, sans aucune mesure qui les justifie.

### E4. Tram entraîné puis masqué ✅ — faible (choix à acter)
Le modèle apprend 10 classes dont Tram (718 clips Melaudis), puis Tram est interdit à l'inférence car
le site n'a pas de tram. Cohérent pour ce site, mais à décider explicitement.

### E5. `strict=False` au chargement ✅ — moyen
`load_from_checkpoint(..., strict=False)` ignore **sans prévenir** les poids qui ne correspondent pas :
une couche mal nommée resterait aléatoire. **Correction** : `strict=True`.

### E6. dBFS présentés comme des niveaux sonores ✅ — faible
Les niveaux sont relatifs au micro (non calibré), pas des dB(A). À présenter comme tels.

### E7. Fichiers juste après minuit 🔍 — faible
`filename_to_abs_hour` suppose que le dossier `16h_00h` ne contient aucun fichier horodaté après
minuit ; un fichier `00:00:xx` y serait placé au début de la journée. À vérifier sur les noms réels.

---

## Ce qui n'est pas une erreur (pour mémoire)

- Spectrogramme rapporté à son propre maximum (`ref=np.max`) : choix volontaire (insensible au gain
  du micro). On le garde (pas de niveau absolu à ce stade).
- Plafond de 1 000 clips par classe, pondération des classes dans la perte, SpecAugment, architecture :
  choix défendables, conservés.

## Décisions à prendre avant de coder les corrections

1. Découpage par **enregistrement** ou par **site** (A5).
2. Fichiers Melaudis à **plusieurs véhicules** et **vélos** (B2, B3).
3. **Format commun** des clips (B4).
4. Sort des **rustines d'inférence** : fenêtres de 1 s, augmentation, seuils (E1 à E3).

---

## Corrections appliquées (code : `src/cnn/`)

Décisions du 07/12 : découpage **par enregistrement** ; Melaudis **un seul véhicule**, vélos retirés ;
entrée de **2 s sans silence ajouté** ; **astuces d'inférence retirées**.

| # | Correction | Où |
|---|---|---|
| A1 | Identifiant de passage IDMT = nom sans micro ni canal : les deux micros restent du même côté | `sources.py`, `idmt()` |
| A2 | Identifiant UrbanSound8K = `fsID` | `sources.py`, `us8k()` |
| A3 | Fonds groupés par séance (IDMT) et par site + date + heure (Melaudis), clé à confirmer en étape 2 | `sources.py` |
| A4 | Rangement train/val/test d'UrbanSound8K ignoré volontairement, redécoupage par `fsID` | `sources.py`, `us8k()` |
| A1-A6 | Découpage 70/15/15 par enregistrement (`StratifiedGroupKFold`, strates classe + base), vérifié par une assertion **qui porte désormais sur les enregistrements** | `preparer.py`, `decouper()` |
| B2, B3 | Seuls les fichiers Melaudis `1V-` sont gardés ; `NoV` → fond ; vélos retirés ; écarts comptés | `sources.py`, `melaudis_vehicules()` |
| B4 | Les 2 s les plus fortes de chaque clip, **sans aucun silence** ; clips de plus de 50 ms trop courts écartés et comptés | `audio.py`, `fenetre_la_plus_forte()` |
| B5 | Lecture tous formats (8 à 32 bits, flottant) ; fichiers illisibles comptés, jamais ignorés en silence. Audit complet en étape 2 | `audio.py`, `preparer.py` |
| C1 | Moyenne et écart-type par bande mel (64 valeurs), sur l'entraînement | `preparer.py`, `modele.py` |
| C2 | PCEN n'est plus calculé | — |
| D1 | Arrêt anticipé et checkpoint sur `val_loss` | `entrainer.py` |
| D2, D3 | Un dossier par exécution : modèle, normalisation, journal et résultats de **cette** exécution | `entrainer.py`, `inference.py` |
| E1-E3 | Inférence = entraînement : fenêtres de 2 s, sans fenêtres de 1 s, sans augmentation, sans seuils manuels | `inference.py` |
| E4 | Tram reste appris (données Melaudis) ; masquage optionnel et explicite (`--masquer-tram`) | `inference.py` |
| E5 | Chargement `strict=True`. Il a d'ailleurs révélé une incohérence pendant les tests (poids des classes), corrigée | `modele.py`, `inference.py` |
| E6 | Niveau nommé `niveau_max_dbfs_relatif` | `inference.py` |

Restent pour l'étape 2, avec les vraies données : B5 (audit complet des formats), B6 (stéréo → mono),
la clé exacte des fonds (A3) et E7 (heures après minuit, qui concerne l'analyse 24 h).

**Validation.** Pipeline complet testé sur un jeu factice qui reproduit les pièges des vraies bases
(`tests/donnees_factices.py`) : 0 passage IDMT et 0 `fsID` à cheval entre parties, formats 8/16/24 bits
et flottant lus, vélos, multi-véhicules et clips trop courts écartés et comptés, entraînement,
évaluation et inférence de bout en bout. Les scores sur ce jeu factice ne veulent rien dire : ce sont
des sons synthétiques.

---

## Résultats de l'audit des données (11/12) et décisions

Audit complet des 41 324 fichiers (`src/donnees/audit.py`, `src/donnees/inspecter.py`).

| # | Constat sur les vraies données | Décision |
|---|---|---|
| A1 | **Confirmé** : 4 645 passages IDMT sur 4 717 (98,5 %) existent en deux exemplaires (micros ME et SE) | groupe = passage (déjà en place) |
| A3 | **Confirmé et plus grave que prévu** : les fonds Melaudis sont des fenêtres de 2 s tous les 1 s d'enregistrements continus (`BG_<site>_<date>_<début>_<position>_<voies>`) : deux fichiers voisins partagent 1 s de son | groupe = site + date + heure de début de l'enregistrement |
| B1 | Les fonds Melaudis sont rangés dans un sous-dossier (`_BG_Final/`) : le code les cherchait à la racine et **les aurait tous ignorés** | lecture récursive |
| B5 | IDMT : 48 kHz, stéréo, flottant 32 bits. Melaudis : 48 kHz, 16 bits, stéréo (véhicules) et mono (fonds). UrbanSound8K : 9 fréquences (11 à 192 kHz), 6 encodages dont 2 ADPCM, mono et stéréo. 0 fichier illisible | lecture tous formats (en place) |
| B6 | **Confirmé** : les deux canaux d'IDMT et de Melaudis viennent de micros décalés d'environ 0,4 ms (corrélation 0,16 et 0,30). Leur moyenne crée des annulations vers 1,1-1,3 kHz : -3,6 et -4,4 dB dans les médiums, au-delà des -3 dB de deux signaux indépendants. UrbanSound8K : effet négligeable (-0,5 à -0,8 dB) | **premier canal** pour tous les fichiers ; c'est aussi la situation du capteur, qui n'a qu'un micro |
| B7 (nouveau) | **3 141 fichiers Melaudis (23 %) étaient ignorés sans le savoir** : des moteurs au ralenti à un feu, sans passage (`…_NoV_…_Idling_…`), dont le nom n'a pas le préfixe `NV-` attendu. Ce sont aussi des fenêtres de 2 s tous les 1 s | **classe fond sonore** (décision du 11/12) ; groupe = séquence continue (clips distants de moins de 2 s) |
| B3 | Il n'existe aucun fichier `0V-NoV` : les 222 « fonds » Melaudis de l'ancien groupe étaient **tous des vélos** | vélos retirés (décision du 07/12) |
| B4 | Clips UrbanSound8K de moins de 2 s : klaxon 191/429 (45 %), chien 246/1 000 (25 %), perceuse 12 %, marteau-piqueur 10 %, sirène 3 % | **écartés** (décision du 11/12) : il reste 238 klaxons et 754 aboiements |

Les passages Melaudis sont eux aussi regroupés par séquence (deux passages à moins de 2 s
d'intervalle partagent du son).
