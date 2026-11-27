"""Lance un entraînement à partir d'un fichier de config.

Entraînement final sur les 100 labels, puis précision sur les 10 000 images de test,
pour chaque graine (tirage des 100 labels). Les résultats vont dans
results/<expérience>.csv (format décrit dans vat_mnist/evaluate.py), puis la
moyenne ± écart-type sur les graines est affichée.

    uv run python scripts/train.py --config configs/vat.yaml                 # graines 0 à 4
    uv run python scripts/train.py --config configs/vat.yaml --seeds 0       # une seule graine
    uv run python scripts/train.py --config configs/vat.yaml --fold 2        # validation croisée : pas de test
    uv run python scripts/train.py --config configs/vat.yaml --iterations 200 --seeds 0   # court essai

Avec --fold, on apprend sur 80 labels et on mesure sur les 20 du bloc : le test
n'est pas chargé et rien n'est écrit dans results/.
"""

import argparse
import time

from vat_mnist.data import load_data
from vat_mnist.evaluate import accuracy, results_path, save_result, summarize
from vat_mnist.train import train
from vat_mnist.utils import get_device, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="fichier de configs/, ex. configs/vat.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="graines des 100 labels")
    parser.add_argument("--fold", type=int, default=None, help="bloc de validation (0 à 4) ; sans : entraînement final")
    parser.add_argument("--iterations", type=int, default=None, help="remplace train.iterations (court essai)")
    parser.add_argument("--output", default=None, help="fichier de résultats (défaut : results/<expérience>.csv)")
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device()
    final = args.fold is None
    output = args.output or results_path(config["name"])
    print(f"Expérience {config['name']} sur {device}, graines {args.seeds}")

    for seed in args.seeds:
        data = load_data(seed=seed, fold=args.fold, include_test=final)
        print(f"\nGraine {seed} : {len(data['y_l'])} labels, {len(data['x_ul'])} images non labellisées")
        start = time.time()
        model, history = train(config, data, seed, device, iterations=args.iterations)
        if not final:
            print(f"Graine {seed}, bloc {args.fold} : précision de validation {history[-1]['precision_val']:.4f}")
            continue
        acc = accuracy(model, data["x_test"], data["y_test"])
        save_result({
            "experience": config["name"], "graine": seed, "precision_test": round(acc, 4),
            "erreur_test": round(100 * (1 - acc), 2), "iterations": history[-1]["iteration"],
            "duree_s": round(time.time() - start, 1),
        }, output)
        print(f"Graine {seed} : précision de test {acc:.4f} (erreur {100 * (1 - acc):.2f} %)")

    if final:
        s = summarize(output)
        print(f"\n{config['name']} sur {s['n_graines']} graines : précision de test "
              f"{s['precision_moyenne']:.4f} ± {s['precision_ecart_type']:.4f}  ({output})")


if __name__ == "__main__":
    main()
