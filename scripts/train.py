"""Entraînement final sur les 100 labels, pour chaque graine, sans test.

Deux scénarios (voir vat_mnist/experiment.py) :
  sans_validation    : réglages de la config (ceux de l'article) et train.iterations ;
  validation_croisee : réglage et nombre d'itérations choisis par scripts/search.py
                       (results/<expérience>_choix.json).
Les réseaux vont dans results/checkpoints/<expérience>/<scénario>/final/graine_<k>.pt et
les courbes dans results/figures/. Le test se mesure ensuite, une seule fois, avec scripts/test.py.

    uv run python scripts/train.py --config configs/vat.yaml --scenario sans_validation
    uv run python scripts/train.py --config configs/vat.yaml --scenario validation_croisee
    uv run python scripts/train.py --config configs/vat.yaml --scenario validation_croisee --seeds 0
"""

import argparse

from vat_mnist import experiment as X
from vat_mnist.utils import get_device, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="fichier de configs/, ex. configs/vat.yaml")
    parser.add_argument("--scenario", required=True, choices=["sans_validation", "validation_croisee"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="graines des 100 labels")
    parser.add_argument("--iterations", type=int, default=None, help="remplace le nombre d'itérations (court essai)")
    args = parser.parse_args()

    config = load_config(args.config)
    name = config["name"]
    if args.scenario == "validation_croisee":
        choice = X.read_choice(name)
        param, value, iterations = choice["parametre"], choice["valeur"], choice["iterations"]
        config = X.set_param(config, param, value)
    else:
        param = config.get("search", {}).get("param")
        value = X.get_param(config, param)
        iterations = config["train"]["iterations"]
    iterations = args.iterations or iterations
    device = get_device()
    print(f"Entraînement final {name}, scénario {args.scenario}, sur {device} : "
          f"{param or 'aucun réglage'}={value}, {iterations} itérations, graines {args.seeds}")

    for seed in args.seeds:
        data = X.data_for(config, seed)
        print(f"\nGraine {seed} : {len(data['y_l'])} labels, {len(data['x_ul'])} images non labellisées")
        X.train_final(config, args.scenario, f"graine_{seed}", seed, iterations, data, device,
                      parametre=param, valeur=value)
    print(f"\nCourbes : {X.figure_dir(name, args.scenario)}")
    print("Étape suivante, une seule fois, quand tous les scénarios sont prêts : scripts/test.py")


if __name__ == "__main__":
    main()
