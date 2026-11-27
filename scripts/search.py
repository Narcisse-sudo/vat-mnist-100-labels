"""Scénario « validation croisée », étape 1 : choisir les réglages sur la validation seulement.

Pour chaque valeur du réglage de la section `search` de la config (ex. vat.eps) et
chaque bloc de validation : apprentissage sur 80 labels, précision mesurée sur les
20 du bloc, réseau enregistré toutes les `checkpoint_every` itérations, courbes
dessinées dans results/figures/. Le test n'est jamais chargé. À la fin, le tableau
des moyennes sur les blocs est affiché et le meilleur réglage est écrit dans
results/<expérience>_choix.json. Étape suivante : scripts/train.py --scenario validation_croisee.

    uv run python scripts/search.py --config configs/vat.yaml
    uv run python scripts/search.py --config configs/vat.yaml --values 5.0 --folds 0 1   # une partie seulement

Un apprentissage déjà fait n'est pas refait : on peut arrêter le script et le relancer
plus tard, ou répartir le travail sur plusieurs soirs.
"""

import argparse

from vat_mnist import experiment as X
from vat_mnist.utils import get_device, load_config

SCENARIO = "validation_croisee"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="fichier de configs/, ex. configs/vat.yaml")
    parser.add_argument("--values", type=float, nargs="+", default=None, help="remplace search.values")
    parser.add_argument("--folds", type=int, nargs="+", default=None, help="remplace search.folds")
    parser.add_argument("--iterations", type=int, default=None, help="remplace search.iterations (court essai)")
    parser.add_argument("--checkpoint-every", type=int, default=None, help="remplace search.checkpoint_every")
    args = parser.parse_args()

    config = load_config(args.config)
    name, s = config["name"], config["search"]
    param = s.get("param")
    values = args.values or s.get("values") or [None]
    folds = args.folds or s["folds"]
    iterations = args.iterations or s["iterations"]
    print(f"Validation croisée {name} sur {get_device()} : {param or 'aucun réglage'} dans {values}, "
          f"blocs {folds}, {iterations} itérations, graine {s['seed']}")

    table, best = X.run_search(config, SCENARIO, s["seed"], folds, values, iterations,
                               args.checkpoint_every or s["checkpoint_every"], device=get_device())
    print(f"\nPrécision de validation moyenne sur les blocs {folds} (± écart-type) :")
    for r in table:
        print(f"  {param or ''}={r['valeur']:<6} itération {r['iteration']:6d} : "
              f"{r['precision_val_moyenne']:.4f} ± {r['precision_val_ecart_type']:.4f}")
    X.write_json(X.choice_path(name), {
        "experience": name, "parametre": param, "valeur": best["valeur_brute"], "iterations": best["iteration"],
        "precision_val_moyenne": best["precision_val_moyenne"], "blocs": folds, "tableau": table})
    print(f"\nRéglage retenu : {param}={best['valeur_brute']}, {best['iteration']} itérations "
          f"(validation {best['precision_val_moyenne']:.4f}) -> {X.choice_path(name)}")
    print(f"Courbes : {X.figure_dir(name, SCENARIO)}")


if __name__ == "__main__":
    main()
