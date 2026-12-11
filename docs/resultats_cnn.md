# Résultats du CNN corrigé (étape 2)

Exécution `runs/cnn/2026-12-11_023813` (RTX 5060, 37 époques, meilleur modèle à l'époque 26).
Test : 1 151 clips, découpage par enregistrement (aucune fuite), 2 s par clip, premier canal.

**Exactitude 81,8 % — F1 macro 0,830.** L'ancien score (89,8 %) n'est pas comparable : il était mesuré
sur un test qui fuyait (A1-A3), avec 5 s de signal, la moyenne des canaux et sans le ralenti au feu.

## Rappel par classe et par origine

| Classe | IDMT | Melaudis | UrbanSound8K |
|---|---|---|---|
| Fond sonore | 70 % (fond, 128) | 98 % (fond, 51) ; 40 % (ralenti, 25) | |
| Voiture | 67 % (73) | 85 % (75) | |
| Camion | 79 % (118) | **30 % (30)** | |
| Bus | 86 % (14) | 69 % (39) | |
| Deux-roues | 100 % (64) | 78 % (37) | |
| Tram | | 95 % (91) | |
| Klaxon / Chien / Sirène / Chantier | | | 100 % (25) / 96 % / 89 % / 79 % |

## Constats

1. **Les erreurs sur le fond sonore viennent surtout d'IDMT**, et non du ralenti comme supposé :
   35 des 43 fonds pris pour un véhicule sont des fonds IDMT (pris pour camion : 20, voiture : 15).
   Hypothèse à vérifier à l'écoute : ces fonds, enregistrés en bord de route entre deux passages,
   contiennent du trafic lointain. Le ralenti (40 %) ne repose que sur 25 clips de test : peu fiable.
2. **Chaque base a « son » camion** : 79 % sur IDMT, 30 % sur Melaudis (confondu avec voiture, bus,
   deux-roues). Les voitures IDMT sont souvent prises pour des camions (21 erreurs). Le modèle apprend
   en partie les particularités de chaque site : à surveiller pour le test sur le terrain (étape 3).
3. **Le micro MEMS bon marché dégrade le fond et la voiture** : rappel 59 % contre 80 % (fond) et 57 %
   contre 78 % (voiture) par rapport au micro de mesure ; égal pour bus et deux-roues. Information utile
   pour le choix du micro du capteur.
4. **La confiance du modèle est informative** : probabilité médiane de 1,00 quand il a raison, 0,61
   quand il se trompe. Un seuil de rejet (« incertain ») pourrait filtrer une partie des erreurs ; à
   régler sur la validation, jamais sur le test.
