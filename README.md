# **Prédiction de MNIST avec uniquement 100 labels**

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
