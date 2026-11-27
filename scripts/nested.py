"""Scénario « validation croisée imbriquée » (sans test).

Pour chaque bloc externe k (section `nested` de la config) :
  1. on refait le choix du réglage par validation croisée sur les 4 autres blocs
     seulement (60 labels appris, 20 en validation), le bloc k étant mis de côté ;
  2. on apprend sur les 80 labels de ces 4 blocs avec le réglage choisi ;
  3. on mesure la précision sur le bloc k, qui n'a servi à aucun choix.
La moyenne sur les blocs externes estime honnêtement ce que vaut la méthode
« choisir sur la validation ». Tous les réseaux et toutes les courbes sont enregistrés ;
les 5 réseaux de l'étape 2 sont aussi testés à la fin par scripts/test.py.

C'est coûteux : par défaut 3 valeurs et 10 000 itérations (au lieu de 4 et 20 000).

    uv run python scripts/nested.py --config configs/vat.yaml
    uv run python scripts/nested.py --config configs/vat.yaml --outer-folds 0 1   # une partie seulement

Ce qui est déjà fait n'est pas refait : on peut arrêter et relancer.
"""

import argparse
import json
import statistics

from vat_mnist import experiment as X
from vat_mnist.utils import get_device, load_config

SCENARIO = "imbriquee"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="fichier de configs/, ex. configs/vat.yaml")
    parser.add_argument("--outer-folds", type=int, nargs="+", default=None, help="remplace nested.outer_folds")
    parser.add_argument("--values", type=float, nargs="+", default=None, help="remplace nested.values")
    parser.add_argument("--iterations", type=int, default=None, help="remplace nested.iterations (court essai)")
    parser.add_argument("--checkpoint-every", type=int, default=None, help="remplace nested.checkpoint_every")
    args = parser.parse_args()

    config = load_config(args.config)
    name, n = config["name"], config["nested"]
    param = config["search"].get("param")
    values = args.values or n.get("values") or [None]
    iterations = args.iterations or n["iterations"]
    every = args.checkpoint_every or n["checkpoint_every"]
    seed, all_folds = n["seed"], config["search"]["folds"]
    device = get_device()
    summary_path = X.nested_path(name)
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"blocs_externes": {}}
    print(f"Validation croisée imbriquée {name} sur {device} : {param} dans {values}, {iterations} itérations")

    for outer in args.outer_folds or n["outer_folds"]:
        inner = [f for f in all_folds if f != outer]
        model_name = f"bloc_externe_{outer}"
        if X.final_path(name, SCENARIO, model_name).exists() and str(outer) in summary["blocs_externes"]:
            print(f"\nBloc externe {outer} : déjà fait, ignoré")
            continue
        print(f"\n===== Bloc externe {outer} : choix sur les blocs {inner} =====")
        _, best = X.run_search(config, SCENARIO, seed, inner, values, iterations, every, outer_fold=outer,
                               device=device)
        value, n_iter = best["valeur_brute"], best["iteration"]
        run_config = X.set_param(config, param, value)
        data = X.data_for(config, seed, val_fold=outer)  # 80 labels appris, bloc externe mesuré seulement
        print(f"\nBloc externe {outer} : choix {param}={value}, {n_iter} itérations ; "
              f"apprentissage sur {len(data['y_l'])} labels")
        _, history = X.train_final(run_config, SCENARIO, model_name, seed, n_iter, data, device,
                                   parametre=param, valeur=value, bloc_externe=outer)
        summary["blocs_externes"][str(outer)] = {
            "parametre": param, "valeur": value, "iterations": n_iter,
            "precision_val_interne": best["precision_val_moyenne"],
            "precision_bloc_externe": history[-1]["precision_val"]}
        _write(summary_path, name, summary)

    _write(summary_path, name, summary)
    print("\nRésumé (précision sur chaque bloc externe, qui n'a servi à aucun choix) :")
    for outer, r in sorted(summary["blocs_externes"].items()):
        print(f"  bloc externe {outer} : {param}={r['valeur']}, {r['iterations']} itérations -> "
              f"{r['precision_bloc_externe']:.4f}")
    if summary.get("precision_moyenne") is not None:
        print(f"  estimation : {summary['precision_moyenne']:.4f} ± {summary['precision_ecart_type']:.4f}")
    print(f"-> {summary_path}\nCourbes : {X.figure_dir(name, SCENARIO)}")


def _write(path, name, summary):
    acc = [r["precision_bloc_externe"] for r in summary["blocs_externes"].values()]
    summary.update(experience=name, precision_moyenne=statistics.mean(acc) if acc else None,
                   precision_ecart_type=statistics.stdev(acc) if len(acc) > 1 else 0.0)
    X.write_json(path, summary)


if __name__ == "__main__":
    main()
