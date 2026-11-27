"""À la toute fin : précision sur les 10 000 images de test, une seule fois, de tous les réseaux finaux.

Cherche les réseaux finaux des trois scénarios (results/checkpoints/<expérience>/<scénario>/final/),
mesure leur précision de test, l'écrit dans results/<expérience>.csv et affiche la moyenne
± écart-type par scénario. Rien n'est réentraîné ni choisi ici : les choix ont été faits
sur la validation.

Un réseau déjà testé n'est pas retesté (pour ne pas être tenté de recommencer jusqu'à
obtenir un meilleur score) ; --force le permet quand même.

    uv run python scripts/test.py --config configs/vat.yaml
"""

import argparse

from vat_mnist import experiment as X
from vat_mnist.evaluate import accuracy, read_results, results_path, save_result, summarize
from vat_mnist.train import load_checkpoint
from vat_mnist.utils import get_device, load_config

SCENARIOS = ["sans_validation", "validation_croisee", "imbriquee"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="fichier de configs/, ex. configs/vat.yaml")
    parser.add_argument("--force", action="store_true", help="retester un réseau déjà testé")
    args = parser.parse_args()

    name = load_config(args.config)["name"]
    output = results_path(name)
    tested = {(r["scenario"], r["modele"]) for r in read_results(output)}
    device = get_device()
    paths = [p for s in SCENARIOS for p in sorted((X.checkpoint_dir(name, s) / "final").glob("*.pt"))]
    if not paths:
        raise SystemExit("Aucun réseau final : lancer d'abord scripts/train.py ou scripts/nested.py")

    test_sets = {}
    for path in paths:
        model, ck = load_checkpoint(path, device)
        key = (ck["scenario"], ck["model_name"])
        if key in tested and not args.force:
            print(f"{key[0]} / {key[1]} : déjà testé, ignoré (--force pour le retester)")
            continue
        flatten = ck["config"]["model"]["name"] == "mlp"
        if flatten not in test_sets:  # le test est le même pour toutes les graines
            d = X.data_for(ck["config"], ck["seed"], include_test=True)
            test_sets[flatten] = (d["x_test"], d["y_test"])
        acc = accuracy(model, *test_sets[flatten])
        save_result({"experience": name, "scenario": ck["scenario"], "modele": ck["model_name"],
                     "graine": ck["seed"], "parametre": ck.get("parametre") or "",
                     "valeur": X.value_label(ck.get("valeur")), "iterations": ck["iteration"],
                     "precision_test": round(acc, 4), "erreur_test": round(100 * (1 - acc), 2)}, output)
        print(f"{key[0]} / {key[1]} : précision de test {acc:.4f} (erreur {100 * (1 - acc):.2f} %)")

    print("\nPrécision de test par scénario (moyenne ± écart-type) :")
    for scenario, s in summarize(output).items():
        print(f"  {scenario:20s} {s['precision_moyenne']:.4f} ± {s['precision_ecart_type']:.4f}  ({s['n']} réseaux)")
    print(f"-> {output}")


if __name__ == "__main__":
    main()
