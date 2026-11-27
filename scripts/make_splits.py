"""Génère les blocs (configs/splits.json) et les empreintes (configs/data_checksums.json).

À exécuter une seule fois pour l'équipe : les deux fichiers sont versionnés et chacun
les relit. L'option --force les régénère.

    uv run python scripts/make_splits.py
"""

import argparse
import json

import numpy as np

from vat_mnist import data as D

SEEDS = range(5)


def balanced_folds(y, rng):
    """10 images par chiffre, soit 2 par chiffre dans chaque bloc."""
    folds = [[] for _ in range(D.N_FOLDS)]
    for digit in range(10):
        chosen = rng.choice(np.flatnonzero(y == digit), D.N_LABELED // 10, replace=False)
        for k, part in enumerate(np.split(chosen, D.N_FOLDS)):
            folds[k] += part.tolist()
    return [sorted(fold) for fold in folds]


def write_json(path, content):
    path.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="régénérer les fichiers existants")
    args = parser.parse_args()
    if (D.SPLITS_FILE.exists() or D.CHECKSUMS_FILE.exists()) and not args.force:
        raise SystemExit("Les fichiers existent déjà : ils sont partagés par l'équipe (--force pour les refaire).")

    checksums, (_, y_train, _, _) = D.compute_checksums()
    y = y_train.numpy()
    splits = {
        "description": "Indices (dans les 40 000 images) des 100 labels, 10 par chiffre, en 5 blocs de 20. "
        "Graine 0 : sélection officielle ; graines 1 à 4 : répétitions.",
        "n_train": D.N_TRAIN,
        "graines": {str(seed): balanced_folds(y, np.random.default_rng([seed, 0])) for seed in SEEDS},
    }
    checksums["blocs"] = D.md5_json(splits)
    write_json(D.SPLITS_FILE, splits)
    write_json(D.CHECKSUMS_FILE, checksums)
    print("Écrits :", D.SPLITS_FILE.name, "et", D.CHECKSUMS_FILE.name)


if __name__ == "__main__":
    main()
