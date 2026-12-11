# Comparaison CNN corrigé / YAMNet modifié (bases publiques)

Même test pour les deux : 1 151 clips, découpage par enregistrement, 2 s, premier canal.
CNN : `runs/cnn/2026-12-11_023813`. YAMNet : `runs/yamnet/2026-12-11_034126`
(phase 1 : 3 époques ; phase 2 : meilleur modèle à l'époque 12, arrêt à 19).

| | CNN corrigé | YAMNet modifié |
|---|---|---|
| Exactitude | 81,8 % | **84,7 %** |
| F1 macro | 0,830 | **0,850** |
| Paramètres | 0,77 M | 3,2 M |
| Entraînement (RTX 5060) | ~10 min | ~1 min |

**L'écart est réel mais modeste** : +3,0 points, intervalle de confiance à 95 % [+0,4 ; +5,6]
(bootstrap par enregistrement) ; test de McNemar sur les mêmes clips p = 0,007 (YAMNet corrige 93 clips
que le CNN rate, le CNN en corrige 59 que YAMNet rate). Limite : un seul entraînement par modèle ;
la variabilité d'un entraînement à l'autre n'est pas mesurée.

## Rappel par classe

| Classe | CNN | YAMNet | Écart |
|---|---|---|---|
| Chantier | 79 % | 92 % | +13 |
| Fond sonore | 74 % | 81 % | +7 (fonds IDMT 70 → 77 ; ralenti 40 → 60) |
| Camion | 69 % | 76 % | +7 (Melaudis 30 → 43) |
| Bus | 74 % | 79 % | +6 |
| Chien / Tram / Sirène | 96 / 95 / 89 % | 97 / 96 / 89 % | ≈ 0 |
| Deux-roues | 92 % | 89 % | -3 |
| Klaxon | 100 % | 96 % | -4 (1 clip sur 25) |
| Voiture | 76 % | 69 % | **-7** (30 voitures prises pour des camions) |

## Constats

1. **Le problème central, voiture/camion, n'est pas résolu** : YAMNet déplace la frontière vers
   « camion » (+7 sur camion, -7 sur voiture). Voitures et camions bien classés : 215/296 pour le CNN,
   214/296 pour YAMNet.
2. **YAMNet gagne sur ce qui n'est pas un passage** : fond sonore (dont le ralenti au feu) et chantier.
3. **YAMNet est insensible au micro bon marché** : dans IDMT, l'écart micro MEMS / micro de mesure
   disparaît (fond 78 % / 77 %, voiture 59 % / 61 %), alors que le CNN perdait ~20 points avec le
   MEMS. Effet plausible du pré-entraînement sur 2 millions de sons enregistrés avec toutes sortes de
   micros. Argument important pour un capteur à micro bon marché.
4. **Surapprentissage plus marqué** : 96 % en entraînement contre 84 % en validation (CNN : 91 / 82).

## Prochaines vérifications

- Répéter chaque entraînement avec 3 graines aléatoires (coût : ~3 min YAMNet, ~30 min CNN) pour
  savoir si les +3 points tiennent.
- Le verdict qui compte : les enregistrements de bord de route (étape 3), puis le coût sur le
  Raspberry Pi (étape 4).
