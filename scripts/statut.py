"""Statut en direct des entraînements : affiche le tableau, ou le recopie dans la feuille de route.

Chaque entraînement (train.py, hpo.py, nested.py) écrit lui-même son état dans
``<paths.results>/statut/<machine>.json`` : en cours, fini, échec ou arrêté, avec
son pas et sa dernière mesure de validation. Ce script rassemble les fichiers de
toutes les machines. Avec ``--maj``, il remplace le tableau « En direct » de
FEUILLE_DE_ROUTE.md (entre les balises ``statut``).

Exemples :
    uv run python scripts/statut.py                 # affiche le tableau
    uv run python scripts/statut.py --maj           # met à jour FEUILLE_DE_ROUTE.md
    uv run python scripts/statut.py --dossier /content/drive/MyDrive/vat-mnist-results/test/statut --maj
"""

import argparse
from pathlib import Path

from vat_mnist.statut import markdown_table, read_all, update_roadmap


def main():
    """Affiche le tableau des entraînements et, avec ``--maj``, le recopie."""
    parser = argparse.ArgumentParser(description="Statut en direct des entraînements")
    parser.add_argument("--dossier", type=Path, default=Path("results/test/statut"),
                        help="dossier <paths.results>/statut (défaut : results/test/statut)")
    parser.add_argument("--maj", action="store_true", help="recopier le tableau dans la feuille de route")
    parser.add_argument("--feuille", type=Path, default=Path("FEUILLE_DE_ROUTE.md"),
                        help="feuille de route à mettre à jour (défaut : FEUILLE_DE_ROUTE.md)")
    args = parser.parse_args()

    table = markdown_table(read_all(args.dossier))
    print(table)
    if args.maj:
        update_roadmap(args.feuille, table)
        print(f"\n{args.feuille} mis à jour.")


if __name__ == "__main__":
    main()
