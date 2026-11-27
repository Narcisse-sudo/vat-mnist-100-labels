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

L'étoile `*` indique la branche sur laquelle on se trouve. Svp que chacun travaille uniquement sur sa branche, jamais sur `main`.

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

