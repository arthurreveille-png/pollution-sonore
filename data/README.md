# Données (non versionnées)

Les fichiers audio ne vont jamais dans Git : trop lourds, et certaines licences interdisent de les
redistribuer. Ce dossier sert seulement à décrire où les mettre. Organisation prévue (étape 2) :

```
data/
├── brut/                 bases téléchargées, jamais modifiées
│   ├── IDMT_Traffic/
│   ├── MELAUDIS_BG/
│   ├── MELAUDIS_Vehicles/
│   └── UrbanSound8K/
├── terrain/              enregistrements du capteur + annotations
└── prepare/              fichiers générés (segments, caractéristiques, découpage)
```

| Base | Classes utiles | Où l'obtenir |
|---|---|---|
| IDMT-Traffic | Car, MC, Bus, Truck, BG | Fraunhofer IDMT (téléchargement public) |
| Melaudis | Car, MC, Bus, Truck, Tram, BG | auprès des auteurs |
| UrbanSound8K | Horn, Dog, Construction, Siren | téléchargement public |
