# Données (non versionnées)

Les fichiers audio ne vont jamais dans Git : trop lourds, et certaines licences interdisent de les
redistribuer. Ce dossier sert seulement à décrire où les mettre. Organisation prévue (étape 2) :

```
data/
├── brut/                 bases téléchargées, jamais modifiées
│   ├── IDMT_Traffic/
│   ├── MELAUDIS_BG/
│   ├── MELAUDIS_Vehicles/
│   └── UrbanSound8K/     version officielle, 5 classes utiles extraites
├── terrain/              enregistrements du capteur + annotations
└── prepare/              fichiers générés (segments, caractéristiques, découpage)
```

| Base | Classes utiles | Source officielle | Taille | Licence |
|---|---|---|---|---|
| IDMT-Traffic | Car, MC, Bus, Truck, BG | https://zenodo.org/records/7551553 | 9,7 Go | CC BY-NC-ND 4.0 |
| Melaudis | Car, MC, Bus, Truck, Tram, BG | Figshare, article 27115870 | — | CC BY 4.0 |
| UrbanSound8K | Horn, Dog, Construction (drilling + jackhammer), Siren | https://zenodo.org/record/1203745 | 6,0 Go | CC BY-NC 3.0 |

Téléchargement et rangement automatiques : `python -m src.donnees.telecharger` (ou le notebook
`notebooks/01_donnees.ipynb`). Les licences interdisent de redistribuer ces fichiers : ils ne vont
jamais dans le dépôt.
