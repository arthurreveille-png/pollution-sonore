# Pollution sonore routière — classification des bruits de trafic

Projet S8, Pôle Projets, CentraleSupélec.

**Objectif.** Un capteur autonome (Raspberry Pi 5 + micro) posé au bord de la route, qui enregistre le son en continu, reconnaît ce qui fait du bruit (voiture, deux-roues, bus, camion, etc.) et ne transmet que des événements, jamais d'audio.

**Point de départ.** Le code du groupe de l'an dernier (`reference/ancien_groupe/`, conservé sans modification et sans sorties). Ce projet repart de ce code uniquement, et non des travaux faits ensuite.

**Deux modèles, menés séparément puis comparés à la fin :**
- le **CNN** de l'ancien groupe, corrigé ;
- **YAMNet** (Google), modifié et ré-entraîné.

---

## Feuille de route

Les étapes se font dans l'ordre. Une étape n'est commencée qu'une fois la précédente validée.

### Étape 1 : corriger l'ancien CNN, sans rien ajouter
- Auditer les notebooks 01 à 06 et confirmer ou infirmer chaque erreur suspectée (`docs/erreurs_ancien_cnn.md`).
- Corriger uniquement les erreurs. Aucune nouvelle fonctionnalité (pas de niveau sonore absolu en entrée, pas de nouvelle architecture).
- Livrable : liste détaillée des erreurs (constat, preuve dans le code, impact, correction) et code corrigé.

### Étape 2 : données d'entraînement
- Récupérer les bases : IDMT-Traffic, Melaudis, UrbanSound8K.
- **Auditer le format de chaque fichier** avant tout traitement : fréquence d'échantillonnage, nombre de canaux, profondeur et type d'encodage (16/24/32 bits, flottant, 8 bits…), durée, niveau moyen. Les bases n'ont pas toutes le même format (UrbanSound8K en particulier est hétérogène).
- Construire un découpage entraînement/validation/test **par enregistrement physique**, sans fuite.
- Ré-entraîner le CNN corrigé et YAMNet modifié **sur les mêmes données et le même découpage**.
- Livrable : `data/` documenté, rapport d'audit des formats, deux modèles entraînés.

### Étape 3 : test sur des enregistrements de bord de route
- Jeu de test terrain : les enregistrements faits par le groupe au bord de la route (en cours d'étiquetage).
- **Ces données servent uniquement à l'évaluation finale.** Elles ne doivent servir ni à l'entraînement, ni au choix des seuils ou des hyperparamètres, ni à aucun réglage : tout cela se fait sur la validation des bases publiques. On ne les regarde qu'une fois les modèles figés.
- Évaluer les deux modèles avec les mêmes métriques : rappel et précision par classe, F1 macro, matrice de confusion, comptage par rapport à la réalité.

### Étape 4 : Raspberry Pi, performances
- Installer les deux modèles sur le Pi 5.
- Mesurer temps d'exécution, facteur temps réel, consommation (repos, temps réel, pleine charge), température, mémoire.

### Étape 5 : capteur autonome
- Le Pi capture lui-même l'audio du micro et le traite en continu, sans fichier audio stocké.
- Démarrage automatique, reprise après coupure, journal des événements.

### Comparaison finale CNN / YAMNet
Précision terrain, coût de calcul et consommation sur le Pi, robustesse.

---

## Organisation du dépôt

```
docs/                      notes, audits, résultats (erreurs_ancien_cnn.md…)
data/                      données (jamais versionnées, voir data/README.md)
notebooks/                 notebooks du projet
src/donnees/               téléchargement des bases, audit des formats
src/cnn/                   code du CNN corrigé
src/yamnet/                code de YAMNet modifié
src/pi/                    code embarqué (Raspberry Pi)
reference/ancien_groupe/   code d'origine, ne pas modifier
```

## Lancer le projet dans Google Colab

1. `notebooks/01_donnees.ipynb` (sans GPU, ~1 h) : télécharge les trois bases depuis leurs sources
   officielles, audite les formats, prépare les données du CNN. Résultats sur votre Drive :
   `pollution-sonore/audit_donnees.json` et `pollution-sonore/prepare_cnn.tar`.
2. `notebooks/02_entrainement_cnn.ipynb` (GPU, ~15 min) : entraîne et évalue le CNN corrigé, copie le
   résultat dans `pollution-sonore/runs/cnn/<date>/` sur votre Drive.

Pour ouvrir un notebook : colab.research.google.com → Fichier → Ouvrir un notebook → GitHub →
`arthurreveille-png/pollution-sonore`.

## CNN corrigé : utilisation en ligne de commande

```bash
pip install -r requirements.txt

# 1. Préparation : inventaire, plafond, log-mel 2 s, découpage par enregistrement, normalisation
python -m src.cnn.preparer --donnees data/brut --sortie data/prepare/cnn

# 2. Entraînement + évaluation sur le test (un dossier par exécution dans runs/cnn/)
python -m src.cnn.entrainer --prep data/prepare/cnn

# 3. Analyse d'enregistrements continus -> événements
python -m src.cnn.inference runs/cnn/<exécution> data/terrain/ --sortie evenements.csv

# Test de bout en bout sur un faux jeu de données
python tests/donnees_factices.py /tmp/faux && python -m src.cnn.preparer --donnees /tmp/faux --sortie /tmp/prep
```

`data/brut` contient `IDMT_Traffic/`, `MELAUDIS_Vehicles/`, `MELAUDIS_BG/` et `UrbanSound8K/`
(version officielle ; l'ancien `us8k_filtered/` est aussi accepté). `python -m src.donnees.telecharger`
les télécharge et les range, `python -m src.donnees.audit` audite leurs formats.

## YAMNet modifié : utilisation

YAMNet (Google) est réécrit en PyTorch avec ses poids d'origine (TensorFlow n'utilise plus les cartes
NVIDIA sous Windows). L'équivalence avec la version de Google est vérifiée par
`tests/test_yamnet_portage.py` (écart de 3·10⁻⁷ sur les sorties). Modifications : bande 50-7 800 Hz,
fenêtre STFT 64 ms, 2 s d'un coup, spectrogramme ramené à son maximum, 10 classes.

```bash
# Audio 16 kHz : mêmes clips, même passage de 2 s, même découpage que le CNN
python -m src.yamnet.preparer_audio --cnn data/prepare/cnn --sortie data/prepare/yamnet_audio_16k.npz
# Entraînement en 2 phases et évaluation (poids de Google téléchargés automatiquement)
python -m src.yamnet.entrainer --audio data/prepare/yamnet_audio_16k.npz
```

## État

| Étape | Statut |
|---|---|
| 1. Corriger l'ancien CNN | corrections codées et testées sur données factices (src/cnn/) ; ré-entraînement à l'étape 2 |
| 2. Données d'entraînement | téléchargement, audit et préparation prêts (notebooks 01 et 02) ; à lancer dans Colab |
| 3. Test terrain | à faire |
| 4. Performances sur le Pi | à faire |
| 5. Capteur autonome | à faire |
