# **Prédiction de MNIST avec uniquement 100 labels**

## Données

| Jeu | Contenu |
|---|---|
| Apprentissage | les 40 000 premières images du jeu d'entraînement officiel de MNIST |
| Labels | 100, soit 10 par chiffre, en 5 blocs de 20 (2 par chiffre) pour la validation croisée : 80 pour apprendre, 20 pour valider |
| Non labellisé | les 40 000 images, moins celles du bloc de validation |
| Test | les 10 000 images du test officiel, à n'utiliser qu'à la fin |

Aucun autre label n'est utilisé. Les indices des 100 labels sont dans `configs/splits.json` :
la **graine 0** est la sélection officielle, les graines 1 à 4 servent aux répétitions.
**Ne pas les régénérer.**

Après le clonage, télécharger et contrôler les données (empreintes MD5 de
`configs/data_checksums.json`), puis lancer les tests :

```bash
uv run python scripts/verify_data.py
uv run pytest
```

Le chargement s'arrête avec une erreur si une empreinte diffère. Dans le code :

```python
from vat_mnist.data import load_data

load_data(seed=0, fold=2)                  # validation croisée : 80 labels, 20 en validation
load_data(seed=0)                          # entraînement final : 100 labels
load_data(seed=0, include_test=True)       # évaluation finale seulement
load_data(seed=0, fold=2, flatten=False)   # images (1, 28, 28) pour un CNN
```

## Expériences

Une expérience = un nom = un fichier de config : `configs/<méthode>_<réseau>.yaml`, avec
`sup`, `rpt`, `vat` ou `vatent` et `mlp` ou `cnn`. Les études, les résultats et les points
de reprise portent ce nom.

```bash
uv run python scripts/hpo.py --config configs/vat_cnn.yaml     # recherche par étapes, sur la validation
uv run python scripts/train.py --config configs/vat_cnn.yaml   # entraînement final, réglages retenus
uv run python scripts/test.py --config configs/vat_cnn.yaml    # test, une seule fois, à la fin
```

Compléments :

```bash
uv run python scripts/nested.py --config configs/vat_cnn.yaml  # validation croisée imbriquée (réglages de la config)
uv run python scripts/compare.py                               # tableaux et figures, après le test
uv run python scripts/statut.py --maj                          # état des entraînements, recopié dans la feuille de route
```

### Recherche des hyperparamètres

Les étapes et leurs valeurs sont dans `hpo.etapes`. Elles sont faites l'une après l'autre, sans
croiser toutes les grilles : chaque étape garde la combinaison de plus faible entropie croisée
moyenne de validation (5 blocs, dernier pas) ; à égalité, la valeur en place est gardée.

| Expérience | Étapes | Entraînements |
|---|---|---|
| `vat` | ε, ξ, bruit, α, K, learning rate, baisse du learning rate, optimiseur | MLP : 130 à 140 ; CNN : 145 à 155 |
| `sup` | bruit, learning rate, baisse du learning rate, optimiseur | MLP : 60 à 70 ; CNN : 75 à 85 |
| `rpt`, `vatent` | ε, avec les réglages retenus pour `vat` sur le même réseau | 45 chacune |

Baisses du learning rate : linéaire, par paliers et pas aléatoire. Pour le CNN s'ajoutent le
cosinus et `1/√t` (`t` en époques, une époque étant un passage sur les images non labellisées),
puis une étape « sans ou avec montée progressive de 5 époques » (CM1).

Lancer `vat` avant `rpt` et `vatent`. Une configuration déjà évaluée n'est pas refaite ; une session
coupée reprend en relançant la même commande, sur la même machine ou avec le même dossier
`results/`. Une meilleure valeur au bord d'une grille est signalée : à discuter avant d'élargir.

Tous les réseaux entraînés sont gardés (poids et réglages) : ceux de la recherche dans
`results/checkpoints/hpo/reseaux/`, ceux de la validation imbriquée dans
`results/checkpoints/imbriquee/reseaux/`, les réseaux finaux dans `results/checkpoints/`. Ces
fichiers ne vont pas sur GitHub : les conserver sur Drive. Seuls les réseaux finaux sont testés.

Les essais et les réglages retenus sont écrits dans `results/test/recherche/`. L'entraînement final
les relit ; il s'arrête si la recherche est absente, inachevée ou faite avec d'autres réglages.
`--sans-recherche` entraîne avec les valeurs du fichier de config (essais).

Avant un long calcul, un essai court vérifie le déroulement ; il est écrit à part, dans
`results/essai_<pas>/`, et n'est jamais testé :

```bash
uv run python scripts/hpo.py --config configs/sup_cnn.yaml --essai 200
uv run python scripts/train.py --config configs/sup_cnn.yaml --essai 200 --seeds 0
```

Pendant l'entraînement, la part maximale et le nombre de chiffres presque absents des
prédictions sur les images sans label sont affichés et suivis dans TensorBoard
(`chiffres_predits`). Cette surveillance n'utilise aucun label et ne sert à aucun choix.

Un résultat n'est repris ou regroupé que si ses réglages et ses données sont identiques ;
sinon le script s'arrête avec un message.

## Mettre en place sa branche en local

Chaque membre a sa propre branche sur GitHub : `feature/<prenom>`
(`narcisse`, `adrien`, `mohamed` ou `ousmane`).

**1. Cloner le dépôt (une seule fois)**

```bash
git clone git@github.com:Narcisse-sudo/vat-mnist-100-labels.git
cd vat-mnist-100-labels
```

**2. Se placer sur sa branche (une seule fois)**

```bash
git fetch origin
git switch --track origin/feature/<prenom>
```

Exemple pour Narcisse : `git switch --track origin/feature/narcisse`

**3. Vérifier**

```bash
git branch -vv
# * feature/<prenom>  xxxxxxx [origin/feature/<prenom>] ...
```

L'étoile `*` indique la branche sur laquelle on se trouve. Chacun travaille uniquement sur sa branche, jamais sur `main`.

**4. Installer l'environnement**

Le projet utilise [uv](https://docs.astral.sh/uv/) et Python 3.13. Si uv n'est pas installé :

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Puis, à la racine du dépôt :

```bash
uv sync
```

Cette commande crée l'environnement `.venv/` et installe exactement les versions de `uv.lock`. Pour vérifier :

```bash
uv run python -c "import vat_mnist, torch, torchvision; print('OK')"
```

Dans VS Code, choisir l'interpréteur `.venv` (aussi pour les notebooks). Pour ajouter un paquet : `uv add <paquet>`, puis commiter `pyproject.toml` et `uv.lock`.

**5. Au quotidien**

```bash
git pull origin main        # récupérer ce qui a été fusionné dans main
uv sync                     # mettre l'environnement à jour si uv.lock a changé
# ... travailler, puis :
git add <fichiers>
git commit -m "message clair"
git push
```

Une fois une partie terminée, ouvrir une Pull Request de `feature/<prenom>` vers `main` sur GitHub.
