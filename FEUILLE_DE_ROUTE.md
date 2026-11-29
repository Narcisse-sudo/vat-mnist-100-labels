# Feuille de route du projet

VAT · MNIST à 100 labels · plan d'Ousmane. Mise à jour : 29 novembre 2026.

> **Pour les humains et pour Claude** : ce fichier est la source commune de l'avancement. Pour changer un statut, modifiez la case de la tâche (`[x]` fait, `[~]` en cours, `[ ]` à faire), puis committez et poussez. Règle de méthode : tous les réglages se choisissent sur la validation, le test ne s'ouvre qu'une fois, à la fin.

## Résumé

| Point | Étape | Statut |
|---|---|---|
| 1 | On repart de zéro | 🟡 En cours |
| 2 | Supprimer les anciens résultats | 🟡 En cours |
| 3 | Base de code | 🟡 En cours |
| 4 | Règles communes | 🟡 En cours |
| 5 | Réglages fixés | ✅ Fait |
| 6 | Hyperparamètres testés | ⬜ À faire |
| 7 | Baisse du taux | 🟡 En cours |
| 8 | Optimiseurs | 🟡 En cours |
| 9 | Recherche, une étape après l'autre | ⬜ À faire |
| 10 | Noms et enregistrements | 🟡 En cours |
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
- [ ] PC d'Ousmane : results/ et optuna.db — **Ousmane**

### Point 3 : Base de code

_Code de Narcisse + 3 morceaux d'Adrien, puis fusion dans dev_

- [x] feature/adrien = code de Narcisse + test unique, modèle choisi par la config, fichier de résultats commun — **Adrien** _(commit ab2998c, 84 tests passent, poussé)_
- [ ] Corrections de Narcisse : compare.py (moyenne ± écart-type au lieu de la meilleure graine), retirer la courbe de test, dépendance « google », commentaire sur xi, arrêt anticipé d'Optuna, erreur de test affichée — **Narcisse** _(à faire avant la fusion dans dev)_
- [ ] Ajouter une cellule scripts/test.py à la fin du carnet Colab — **Narcisse**
- [ ] Pull request feature/adrien → dev — **Adrien** _(après les corrections)_

### Point 4 : Règles communes

_40 000 images, 100 labels en 5 blocs, 100 000 pas_

- [x] Choix sur l'entropie croisée moyenne de validation, graine 0, 5 blocs — **Narcisse**
- [ ] Passer les configs à 100 000 pas (elles sont à 20 000) — **Adrien** _(proposé, prévenir Narcisse avant)_

### Point 5 : Réglages fixés

_Ne changent plus_

- [x] MLP 784-1200-600-300-150-10, lots de 64 et 256, poids de l'entropie à 1, BatchNorm figée sur les passages perturbés — **Narcisse**

### Point 6 : Hyperparamètres testés

_Point de départ : bruit 0,5 ; xi 0,01 ; alpha 1 ; K 1 ; taux 0,002 ; baisse linéaire ; Adam_

- [ ] Mettre le point de départ dans les configs : bruit 0,5 et baisse linéaire (aujourd'hui bruit 0 et ×0,9) — **Adrien** _(proposé)_
- [ ] Grille de ε de 0,05 à 10 (aujourd'hui de 0,3 à 8) — **Adrien** _(proposé)_
- [ ] Étendre la recherche à xi, bruit, alpha, K et taux de départ (aujourd'hui seul ε est cherché) — **À répartir**

### Point 7 : Baisse du taux

_Trois méthodes à comparer_

- [x] a) Linéaire : constant jusqu'à 50 000 pas, puis baisse jusqu'à 0 — **Narcisse** _(déjà dans son code)_
- [ ] b) Exponentielle : ×0,9 tous les 5 000 pas — **Adrien** _(proposé, presque déjà là)_
- [ ] c) Pas aléatoire : coder, tester sur des essais courts, mesurer précision et durée — **Adrien** _(proposé)_

### Point 8 : Optimiseurs

_Adam, AdamW, RAdam, chacun avec 3 taux de départ_

- [x] Adam (référence) — **Narcisse**
- [ ] Choisir AdamW (décroissance 0,01) ou RAdam dans la config, avec des tests — **Adrien** _(proposé)_

### Point 9 : Recherche, une étape après l'autre

_ε, xi, bruit, alpha, K, taux, baisse, optimiseur_

- [ ] VAT + MLP : 27 configurations, 135 entraînements, environ 52 h de GPU sur Colab — **À répartir**
- [ ] RPT et VAT + entropie : chercher seulement ε (50 entraînements chacun) — **À répartir**
- [ ] Supervisé seul : bruit, taux, baisse, optimiseur — **À répartir**

### Point 10 : Noms et enregistrements

_Une expérience = un nom = un fichier de config_

- [ ] Configs sup_mlp, rpt_mlp, vat_mlp, vatent_mlp, puis les mêmes en _cnn — **Groupe**
- [x] Chaque réseau enregistré avec son nom, ses réglages, la graine, le bloc et le pas — **Adrien** _(repris dans feature/adrien)_

### Point 11 : Test final

_Une seule fois, à la toute fin_

- [ ] Désigner la méthode retenue sur la validation, écrire la liste des réseaux finaux (graines 0 à 4) — **Groupe**
- [ ] Tester une seule fois, publier moyenne et écart-type — **Groupe**

### Point 12 : CNN

_Mêmes données, mêmes règles_

- [x] Le CNN se branche en une ligne dans REGISTRY (models.py) — **Adrien**
- [ ] Écrire et entraîner le CNN — **Ousmane** _(son avancement n'est pas connu ici)_

### Hors plan : Hors plan : rapport, oral, communication

_Ce que demande le sujet_

- [x] Diagnostic : à ε = 1 et 2, le réseau se replie sur quelques chiffres — **Adrien**
- [~] Envoyer au groupe le message de synthèse et confirmer les points 7 et 8 — **Adrien** _(brouillon prêt)_
- [~] Fiche de questions pour l'oral — **Adrien** _(chiffres à compléter après le test)_
- [ ] Rapport : méthodes, baseline (100 exemples seuls), résultats, références, code commenté en annexe — **Groupe**
- [ ] Oral : 15 min + 10 min de questions, rapport papier à rendre — **Groupe**

## Par personne

**Adrien** : Pull request feature/adrien → dev (point 3) ; Passer les configs à 100 000 pas (elles sont à 20 000) (point 4) ; Mettre le point de départ dans les configs : bruit 0,5 et baisse linéaire (aujourd'hui bruit 0 et ×0,9) (point 6) ; Grille de ε de 0,05 à 10 (aujourd'hui de 0,3 à 8) (point 6) ; b) Exponentielle : ×0,9 tous les 5 000 pas (point 7) ; c) Pas aléatoire : coder, tester sur des essais courts, mesurer précision et durée (point 7) ; Choisir AdamW (décroissance 0,01) ou RAdam dans la config, avec des tests (point 8) ; Envoyer au groupe le message de synthèse et confirmer les points 7 et 8 (point +) ; Fiche de questions pour l'oral (point +)

**Narcisse** : PC et Drive de Narcisse : results/, optuna.db, sorties du carnet Colab qui montrent des erreurs de test (point 2) ; Corrections de Narcisse : compare.py (moyenne ± écart-type au lieu de la meilleure graine), retirer la courbe de test, dépendance « google », commentaire sur xi, arrêt anticipé d'Optuna, erreur de test affichée (point 3) ; Ajouter une cellule scripts/test.py à la fin du carnet Colab (point 3)

**Ousmane** : PC d'Ousmane : results/ et optuna.db (point 2) ; Écrire et entraîner le CNN (point 12)

**Mohamed** : aucune tâche notée, rôle à préciser

**Groupe** : Le rapport signale que le test avait été consulté avant (point 1) ; Configs sup_mlp, rpt_mlp, vat_mlp, vatent_mlp, puis les mêmes en _cnn (point 10) ; Désigner la méthode retenue sur la validation, écrire la liste des réseaux finaux (graines 0 à 4) (point 11) ; Tester une seule fois, publier moyenne et écart-type (point 11) ; Rapport : méthodes, baseline (100 exemples seuls), résultats, références, code commenté en annexe (point +) ; Oral : 15 min + 10 min de questions, rapport papier à rendre (point +)

**À répartir** : Étendre la recherche à xi, bruit, alpha, K et taux de départ (aujourd'hui seul ε est cherché) (point 6) ; VAT + MLP : 27 configurations, 135 entraînements, environ 52 h de GPU sur Colab (point 9) ; RPT et VAT + entropie : chercher seulement ε (50 entraînements chacun) (point 9) ; Supervisé seul : bruit, taux, baisse, optimiseur (point 9)
