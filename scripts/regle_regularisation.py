"""Applique la règle des régularisations de sup_cnn, sur la validation seulement.

Lit le fichier de recherche de la baseline (configs/sup_cnn.yaml) et ceux des variantes
(``<paths.results>/recherche/sup_cnn_seed0.json`` de chaque config), jamais le test.

Exemples :
    uv run python scripts/regle_regularisation.py phase1 --config configs/regularisation/sup_cnn_dropout2d_phase1.yaml --cle dropout2d
    uv run python scripts/regle_regularisation.py phase1 --config configs/regularisation/sup_cnn_decalage_moyen.yaml
    uv run python scripts/regle_regularisation.py phase2 --cle dropout2d --config configs/regularisation/sup_cnn_dropout2d_phase2.yaml
    uv run python scripts/regle_regularisation.py phase2 --decalage
"""

import argparse
from pathlib import Path

from vat_mnist import regularisation as R
from vat_mnist.search import choice_path
from vat_mnist.utils import load_config

BASELINE = Path("configs/sup_cnn.yaml")
DECALAGE = {f: Path(f"configs/regularisation/sup_cnn_decalage_{f}.yaml") for f in ("faible", "moyen", "fort")}


def fichier(config, seed=0):
    return choice_path(load_config(config), seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["phase1", "phase2"])
    parser.add_argument("--config", type=Path, help="config de la variante")
    parser.add_argument("--cle", help="réglage cherché dans la config (dropout2d) ; absent pour le décalage")
    parser.add_argument("--decalage", action="store_true", help="phase 2 du décalage : trois configs faible, moyen, fort")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    baseline = R.blocs_retenus(fichier(BASELINE, args.seed))
    print(f"Baseline sup_cnn : CE par bloc {[round(x, 4) for x in baseline]}, moyenne {R.moyenne(baseline):.4f}")

    if args.phase == "phase1":
        if args.cle:
            valeurs = R.blocs_par_valeur(fichier(args.config, args.seed), args.cle)
            if len(valeurs) != 1:
                parser.error("la phase 1 attend une seule valeur dans la config")
            variante = next(iter(valeurs.values()))
        else:
            variante = R.blocs_retenus(fichier(args.config, args.seed))
        verdict = R.phase1(variante, baseline)
        print(f"Variante : CE par bloc {[round(x, 4) for x in variante]}")
        print(f"Blocs gagnés : {verdict['gagnes']}/5 | CE moyenne {verdict['ce_variante']:.4f} contre "
              f"{verdict['ce_baseline']:.4f} | {'PASSE' if verdict['passe'] else 'NE PASSE PAS'}")
        return

    if args.decalage:
        forces = {f: R.blocs_retenus(fichier(c, args.seed)) for f, c in DECALAGE.items()}
    else:
        forces = R.blocs_par_valeur(fichier(args.config, args.seed), args.cle)
    verdict = R.phase2(forces, baseline)
    for force, ce in verdict["ce_forces"].items():
        print(f"Force {force} : CE moyenne {ce:.4f} ({'<=' if verdict['au_plus_baseline'][force] else '>'} baseline)")
    print(f"Verdict : {verdict['verdict']}")


if __name__ == "__main__":
    main()
