"""Télécharge MNIST, contrôle les empreintes MD5 et affiche la pré-analyse des données.

À exécuter après le premier clonage (et sur Colab) :

    uv run python scripts/verify_data.py
"""

import torch

from vat_mnist import data as D


def per_digit(labels):
    return torch.bincount(labels, minlength=10).tolist()


def main():
    x_train, y_train, x_test, y_test = D.verify_data()
    expected = D.read_json(D.CHECKSUMS_FILE)

    print("1. Empreintes MD5 : toutes conformes")
    for name, value in expected["fichiers"].items():
        print(f"   {name:26s} {value}")
    for name, value in expected["jeux"].items():
        print(f"   jeu {name:22s} {value}")
    print(f"   blocs (splits.json)        {expected['blocs']}")

    print("\n2. Effectifs par chiffre (0 à 9)")
    print(f"   apprentissage {len(y_train):6d} {per_digit(y_train)}")
    print(f"   test          {len(y_test):6d} {per_digit(y_test)}")
    print(f"   forme des images : {tuple(x_train.shape[1:])}, pixels de {x_train.min().item()} à {x_train.max().item()}")

    print("\n3. Labels et blocs, pour chaque graine")
    splits = D.read_json(D.SPLITS_FILE)["graines"]
    for seed in sorted(splits, key=int):
        folds = D.load_folds(int(seed))
        labeled = torch.cat(folds)
        assert len(labeled.unique()) == D.N_LABELED, "blocs non disjoints"
        assert 0 <= labeled.min() and labeled.max() < D.N_TRAIN, "indice hors des 40 000"
        print(f"   graine {seed} tailles {[len(f) for f in folds]}  par chiffre {per_digit(y_train[labeled])}")

    print("\n4. Absence de fuite (graine 0)")
    for fold in range(D.N_FOLDS):
        d = D.load_data(seed=0, fold=fold)
        val = set(d["idx_val"].tolist())
        common_l = len(val & set(d["idx_l"].tolist()))
        common_ul = len(val & set(d["idx_ul"].tolist()))
        assert common_l == 0 and common_ul == 0, "fuite entre validation et apprentissage"
        assert "x_test" not in d and "y_ul" not in d
        print(f"   bloc {fold} : appris {len(d['idx_l'])} labels, validé {len(val)}, "
              f"non labellisé {len(d['idx_ul'])}, communs avec la validation {common_l} et {common_ul}")
    final = D.load_data(seed=0)
    print(f"   final  : {len(final['idx_l'])} labels, non labellisé {len(final['idx_ul'])}, test non chargé")


if __name__ == "__main__":
    main()
