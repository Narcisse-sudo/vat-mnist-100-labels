"""Phase de test, à la toute fin : chaque réseau final est testé une seule fois.

Lit la liste des réseaux finaux écrite par ``scripts/train.py``
(``<paths.results>/<nom de la config>_modeles.json``) et, pour chacun :

1. refuse de le retester s'il l'a déjà été (sauf ``--force``) : on ne recommence
   pas un test jusqu'à obtenir un meilleur score ;
2. l'évalue sur les 10 000 images du test officiel (``evaluate.test_model`` :
   métriques, matrice de confusion, figures) ;
3. ajoute une ligne au fichier de résultats commun à toutes les méthodes et à
   tous les réseaux, ``<paths.results>/resultats.csv`` (une ligne par réseau).

Puis il écrit le résumé de la config (moyenne ± écart-type sur les graines),
``<paths.results>/<nom de la config>.json``, lu par ``scripts/compare.py``.
Rien n'est choisi ici : ε et le nombre de pas ont été choisis sur la validation.

Exemples :
    uv run python scripts/test.py --config configs/vat_cnn.yaml
    uv run python scripts/test.py --config configs/sup_cnn.yaml
"""

import argparse
import csv
import json
import logging
import statistics
from pathlib import Path

import torch

from vat_mnist.evaluate import test_model
from vat_mnist.utils import load_config, model_fingerprint, setup_logging

logger = logging.getLogger("test")

RESULTS_COLUMNS = ["experience", "config", "modele", "graine", "eps", "n_updates",
                   "erreur_test", "precision_test", "f1_macro", "checkpoint", "empreinte"]


def read_results(path):
    """Lignes du fichier de résultats commun ([] s'il n'existe pas encore)."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_result(row, path):
    """Ajoute (ou remplace, avec --force) la ligne d'un réseau, repéré par son nom."""
    path = Path(path)
    rows = [r for r in read_results(path) if r["modele"] != row["modele"]] + [row]
    rows.sort(key=lambda r: (r["experience"], r["config"], r["modele"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in RESULTS_COLUMNS} for r in rows)


def summarize(runs, config, method, n_updates):
    """Moyenne ± écart-type sur les graines (erreur et exactitude en %, F1 macro)."""
    summary = {"method": method, "config": config, "n_updates": n_updates}
    for key, scale in [("err", 100), ("acc", 100), ("f1_macro", 1)]:
        values = [scale * r[f"test_{key}"] for r in runs]
        summary[f"{key}_mean"] = statistics.mean(values)
        summary[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else None
    summary["runs"] = runs
    return summary


def main():
    """Teste les réseaux finaux pas encore testés d'une config, puis écrit son résumé."""
    parser = argparse.ArgumentParser(description="Test final, une seule fois par réseau")
    parser.add_argument("--config", type=Path, required=True, help="config de l'expérience")
    parser.add_argument("--force", action="store_true", help="retester un réseau déjà testé")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)

    cfg = load_config(args.config)
    paths = cfg["paths"]
    out_dir = Path(paths["results"])
    stem = args.config.stem
    manifest_path = out_dir / f"{stem}_modeles.json"
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} absent : lancez d'abord scripts/train.py --config {args.config}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results_csv = out_dir / "resultats.csv"
    runs_dir = out_dir / "runs"
    tested = {r["modele"]: r.get("empreinte") for r in read_results(results_csv)}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Contrôles avant tout test : une seule campagne, aucun réseau modifié depuis son test.
    if len({json.dumps(e.get("reglages"), sort_keys=True) for e in manifest.values()}) > 1:
        raise SystemExit(f"{manifest_path} mélange des entraînements aux réglages différents : aucun test lancé.")
    fingerprints = {name: model_fingerprint(entry["checkpoint"]) for name, entry in manifest.items()}
    changed = [n for n, f in fingerprints.items() if n in tested and tested[n] != f]
    if changed and not args.force:
        raise SystemExit(f"Réseaux modifiés depuis leur test : {', '.join(sorted(changed))}. Le test a déjà "
                         "servi ; --force le relance, à signaler dans le rapport.")

    for name, entry in sorted(manifest.items()):
        if name in tested and not args.force:
            logger.info("%s : déjà testé, ignoré (--force pour le retester)", name)
            continue
        result = test_model(entry["checkpoint"], device=device, log_dir=entry.get("log_dir"),
                            out_dir=out_dir / "probs", figures_dir=Path(paths["figures"]) / "modeles")
        result["checkpoint"] = entry["checkpoint"]
        result["empreinte"] = fingerprints[name]
        runs_dir.mkdir(parents=True, exist_ok=True)
        (runs_dir / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        save_result({"experience": entry["experience"], "config": entry["config"], "modele": name,
                     "graine": result["seed"], "eps": "" if result["eps"] is None else result["eps"],
                     "n_updates": result["n_updates"], "erreur_test": round(100 * result["test_err"], 2),
                     "precision_test": round(100 * result["test_acc"], 2),
                     "f1_macro": round(result["test_f1_macro"], 4), "checkpoint": entry["checkpoint"],
                     "empreinte": fingerprints[name]},
                    results_csv)

    # Résumé de la config, à partir de tous ses réseaux testés.
    runs = [json.loads((runs_dir / f"{name}.json").read_text(encoding="utf-8"))
            for name in sorted(manifest) if (runs_dir / f"{name}.json").exists()]
    if not runs:
        raise SystemExit("Aucun réseau testé.")
    summary = summarize(runs, str(args.config), cfg["method"]["name"], cfg["train"]["n_updates"])
    logger.info(f"{'graine':>6} | {'eps':>5} | {'erreur':>8} | {'exactitude':>10} | {'F1 macro':>8}")
    for r in runs:
        logger.info(f"{r['seed']:>6} | {str(r['eps']):>5} | {100 * r['test_err']:>6.2f} % | "
                    f"{100 * r['test_acc']:>8.2f} % | {r['test_f1_macro']:>8.4f}")
    if summary["err_std"] is None:
        logger.info("Erreur de test : %.2f %% (un seul réseau)", summary["err_mean"])
    else:
        logger.info("Erreur de test : %.2f ± %.2f %% | exactitude %.2f ± %.2f %% | F1 macro %.4f ± %.4f "
                    "(%d réseaux)", summary["err_mean"], summary["err_std"], summary["acc_mean"],
                    summary["acc_std"], summary["f1_macro_mean"], summary["f1_macro_std"], len(runs))
    out = out_dir / f"{stem}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Résumé écrit dans %s ; une ligne par réseau dans %s", out, results_csv)


if __name__ == "__main__":
    main()
