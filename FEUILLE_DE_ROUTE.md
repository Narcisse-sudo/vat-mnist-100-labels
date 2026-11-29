# Feuille de route du projet

VAT · MNIST à 100 labels · plan d'Ousmane. Mise à jour : 29 novembre 2026.

> Ce fichier est la source commune de l'avancement. Les règles de mise à jour sont juste en dessous. Règle de méthode : tous les réglages se choisissent sur la validation, le test ne s'ouvre qu'une fois, à la fin.

## Règles de mise à jour

1. **Ce fichier est la source commune.** La page web n'en est qu'une vitrine.
2. **Les tâches se cochent par celui qui les a faites**, dans le même commit que le travail : `[x]` fait, `[~]` en cours, `[ ]` à faire. Mettre à jour la date en haut.
3. **Cocher seulement ce qui est vérifié** (tests passés, fichier présent). Une nouvelle tâche s'ajoute sous le bon point, avec le nom de la personne.
4. **Aucun chiffre de test ici avant le test final (point 11).** Seulement la validation.
5. **La section « En direct » se remplit toute seule** : chaque entraînement écrit son état dans `results/test/statut/<machine>.json`, puis `uv run python scripts/statut.py --maj` recopie le tableau ci-dessous. Ne pas la modifier à la main. Sur Colab, nommer sa machine avant de lancer : `import os; os.environ["VAT_MACHINE"] = "colab-prenom"`.

## En direct : entraînements

<!-- statut:debut -->
_Aucun entraînement enregistré pour l'instant._
<!-- statut:fin -->

## Résumé

| Point | Étape | Statut |
|---|---|---|
| 1 | On repart de zéro | 🟡 En cours |
| 2 | Supprimer les anciens résultats | 🟡 En cours |
| 3 | Base de code | 🟡 En cours |
| 4 | Règles communes | ✅ Fait |
| 5 | Réglages fixés | ✅ Fait |
| 6 | Hyperparamètres testés | ✅ Fait |
| 7 | Baisse du taux | 🟡 En cours |
| 8 | Optimiseurs | ✅ Fait |
| 9 | Recherche, une étape après l'autre | ⬜ À faire |
| 10 | Noms et enregistrements | ✅ Fait |
| 11 | Test final | ⬜ À faire |
| 12 | CNN | 🟡 En cours |
| + | Hors plan : rapport, oral, communication | 🟡 En cours |

## Détail

### Point 1 : On repart de zéro

_Tous les choix sur la validation, le test seulement à la fin_

- [x] Le test ne s'ouvre qu'une fois, avec scripts/test.py (refuse de retester un réseau) — **Adrien**
- [ ] Le rapport signale que le test avait été consulté avant — **Groupe**

### Point 2 : Supprimer les anciens résultats

_results/, optuna.db, sorties des carnets_

- [x] PC d'Adrien : results/ vidé, copie gardée hors du dépôt — **Adrien**
- [ ] PC et Drive de Narcisse : results/, optuna.db, sorties du carnet Colab qui montrent des erreurs de test — **Narcisse**
- [x] PC d'Ousmane : results/ et optuna.db — **Ousmane**

### Point 3 : Base de code

_Code de Narcisse + 3 morceaux d'Adrien, puis fusion dans dev_

- [x] feature/adrien = code de Narcisse + test unique, modèle choisi par la config, fichier de résultats commun — **Adrien** _(commit ab2998c, 84 tests passent, poussé)_
- [x] Corrections : compare.py (moyenne ± écart-type au lieu de la meilleure graine), courbe de test retirée, dépendance « google », commentaire sur xi, arrêt anticipé d'Optuna, erreur de test affichée — **Ousmane**
- [x] Cellule scripts/test.py dans le carnet Colab, désactivée par défaut — **Ousmane**
- [ ] Pull request feature/adrien → dev — **Adrien** _(proposé : remplacée par celle de feature/ousmane, qui contient ces commits)_
- [ ] Pull request feature/ousmane → dev — **Ousmane**

### Point 4 : Règles communes

_40 000 images, 100 labels en 5 blocs, 100 000 pas_

- [x] Choix sur l'entropie croisée moyenne de validation, graine 0, 5 blocs — **Narcisse**
- [x] Configs à 100 000 pas — **Ousmane**

### Point 5 : Réglages fixés

_Ne changent plus_

- [x] MLP 784-1200-600-300-150-10, lots de 64 et 256, poids de l'entropie à 1, BatchNorm figée sur les passages perturbés — **Narcisse**

### Point 6 : Hyperparamètres testés

_Point de départ : bruit 0,5 ; xi 0,01 ; alpha 1 ; K 1 ; taux 0,002 ; baisse linéaire ; Adam_

- [x] Point de départ dans les configs : bruit 0,5 (MLP et CNN) et baisse linéaire — **Ousmane**
- [x] Grille de ε de 0,05 à 8 (limite ramenée de 10 à 8 après la réunion) — **Ousmane**
- [x] Recherche par étapes de tous les réglages (scripts/hpo.py, hpo.etapes des configs) ; réglages retenus relus par scripts/train.py — **Ousmane**

### Point 7 : Baisse du taux

_Trois méthodes à comparer_

- [x] a) Linéaire : constant jusqu'à 50 000 pas, puis baisse jusqu'à 0 — **Narcisse** _(déjà dans son code)_
- [x] b) Exponentielle : ×0,9 tous les 5 000 pas — **Ousmane**
- [~] c) Pas aléatoire : codé et testé ; sur essais courts (CPU), environ 3,6 fois plus lent par pas ; précision à mesurer sur les entraînements complets — **Ousmane**
- [x] CNN seul : cosinus, 1/√t (en époques) et montée progressive de 5 époques, codés et testés — **Ousmane**

### Point 8 : Optimiseurs

_Adam, AdamW, RAdam, chacun avec 3 taux de départ_

- [x] Adam (référence) — **Narcisse**
- [x] AdamW (décroissance 0,01) et RAdam au choix dans la config, avec des tests — **Ousmane**

### Point 9 : Recherche, une étape après l'autre

_ε, xi, bruit, alpha, K, taux, baisse, optimiseur_

- [ ] VAT + MLP : 26 à 28 configurations, 130 à 140 entraînements, environ 50 à 55 h de GPU, davantage avec le pas aléatoire — **À répartir** _(à terminer avant RPT et VAT + entropie)_
- [ ] RPT et VAT + entropie : chercher seulement ε (45 entraînements chacun) — **À répartir**
- [ ] Supervisé seul : bruit, taux, baisse, optimiseur (60 à 70 entraînements) — **À répartir**

### Point 10 : Noms et enregistrements

_Une expérience = un nom = un fichier de config_

- [x] Configs sup_mlp, rpt_mlp, vat_mlp, vatent_mlp, puis les mêmes en _cnn — **Ousmane**
- [x] Chaque réseau enregistré avec son nom, ses réglages, la graine, le bloc et le pas — **Adrien** _(repris dans feature/adrien)_

### Point 11 : Test final

_Une seule fois, à la toute fin_

- [ ] Désigner la méthode retenue sur la validation, écrire la liste des réseaux finaux (graines 0 à 4) — **Groupe**
- [ ] Tester une seule fois, publier moyenne et écart-type — **Groupe**

### Point 12 : CNN

_Mêmes données, mêmes règles_

- [x] Le CNN se branche en une ligne dans REGISTRY (models.py) — **Adrien**
- [x] Écrire le CNN (models.py), ses quatre configs et ses tests — **Ousmane**
- [ ] Mesurer le temps sur GPU, puis lancer les recherches et les entraînements du CNN — **Ousmane**

### Hors plan : rapport, oral, communication

_Ce que demande le sujet_

- [x] Diagnostic : à ε = 1 et 2, le réseau se replie sur quelques chiffres — **Adrien**
- [~] Envoyer au groupe le message de synthèse et confirmer les points 7 et 8 — **Adrien** _(brouillon prêt)_
- [x] Statut en direct : chaque entraînement écrit lui-même s'il est en cours ou fini (scripts/statut.py) — **Adrien**
- [~] Fiche de questions pour l'oral — **Adrien** _(chiffres à compléter après le test)_
- [ ] Rapport : méthodes, baseline (100 exemples seuls), résultats, références, code commenté en annexe — **Groupe**
- [ ] Oral : 15 min + 10 min de questions, rapport papier à rendre — **Groupe**

## Par personne

**Adrien** : Pull request feature/adrien → dev (point 3) ; Envoyer au groupe le message de synthèse et confirmer les points 7 et 8 (point +) ; Fiche de questions pour l'oral (point +)

**Narcisse** : PC et Drive de Narcisse : results/, optuna.db, sorties du carnet Colab qui montrent des erreurs de test (point 2)

**Ousmane** : Pull request feature/ousmane → dev (point 3) ; c) Pas aléatoire : codé et testé ; sur essais courts (CPU), environ 3,6 fois plus lent par pas ; précision à mesurer sur les entraînements complets (point 7) ; Mesurer le temps sur GPU, puis lancer les recherches et les entraînements du CNN (point 12)

**Groupe** : Le rapport signale que le test avait été consulté avant (point 1) ; Désigner la méthode retenue sur la validation, écrire la liste des réseaux finaux (graines 0 à 4) (point 11) ; Tester une seule fois, publier moyenne et écart-type (point 11) ; Rapport : méthodes, baseline (100 exemples seuls), résultats, références, code commenté en annexe (point +) ; Oral : 15 min + 10 min de questions, rapport papier à rendre (point +)

**À répartir** : VAT + MLP : 26 à 28 configurations, 130 à 140 entraînements, environ 50 à 55 h de GPU, davantage avec le pas aléatoire (point 9) ; RPT et VAT + entropie : chercher seulement ε (45 entraînements chacun) (point 9) ; Supervisé seul : bruit, taux, baisse, optimiseur (60 à 70 entraînements) (point 9)
