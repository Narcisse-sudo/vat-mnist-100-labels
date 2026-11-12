# Règles de travail en équipe

## Branches

| Branche | Rôle |
|---|---|
| `main` | Version stable. **Personne ne pousse directement dessus.** |
| `feature/narcisse` | Branche de Narcisse |
| `feature/adrien` | Branche d'Adrien |
| `feature/mohamed` | Branche de Mohamed |
| `feature/ousmane` | Branche d'Ousmane |

Tout passe par une **Pull Request** `feature/xxx` → `main`, relue par au moins un autre membre.

Le fichier `.github/CODEOWNERS` ajoute automatiquement tous les membres comme relecteurs
de chaque Pull Request : chacun reçoit une notification « review requested ».

## Répartition des fichiers

Chacun modifie en priorité **ses** fichiers, pour éviter les conflits.

| Membre | Fichiers |
|---|---|
| à définir | `src/vat_mnist/data.py`, `configs/` |
| à définir | `src/vat_mnist/models.py` |
| à définir | `src/vat_mnist/losses.py`, `tests/` |
| à définir | `src/vat_mnist/train.py`, `evaluate.py`, `scripts/` |

Fichiers partagés (`README.md`, `pyproject.toml`, `.gitignore`) : prévenir le groupe avant de les modifier.

## Cycle de travail

```bash
# 1. Avant de commencer : récupérer le travail fusionné par les autres
git checkout feature/<prenom>
git fetch origin
git merge origin/main

# 2. Travailler, puis committer par petites étapes
git add <fichiers>
git commit -m "Ex : Ajout du tirage des 100 labels équilibrés"

# 3. Pousser sur sa branche
git push

# 4. Ouvrir une Pull Request vers main sur GitHub
```

Préférer des **petites PR fréquentes** à une grosse PR à la fin : plus on attend, plus les conflits sont gros.

## Conventions

- **Messages de commit** en français, au présent, qui disent ce que fait le commit
  (« Ajout de la perte VAT », « Correction de la normalisation »).
- **Notebooks** : un notebook par personne, préfixé par son prénom
  (`notebooks/narcisse_exploration.ipynb`). Vider les sorties avant de committer
  si elles sont volumineuses. Le code réutilisable va dans `src/`, pas dans les notebooks.
- **Hyperparamètres** : dans `configs/*.yaml`, jamais en dur dans le code.
- **Ne jamais committer** : données MNIST, checkpoints (`.pt`), PDF de l'article.

## En cas de conflit

1. `git merge origin/main` signale les fichiers en conflit.
2. Ouvrir chaque fichier, garder la bonne version entre les marqueurs `<<<<<<<`, `=======`, `>>>>>>>`
   (VS Code propose « Accept Current / Incoming / Both »).
3. `git add <fichier>` puis `git commit`.
4. En cas de doute, demander à l'auteur de l'autre modification avant de trancher.
