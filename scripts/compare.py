"""Comparaison des méthodes : tableaux et figures à partir des résultats du test.

Lit, pour chaque config, le fichier de résultats écrit par scripts/test.py
(``<paths.results>/<nom de la config>.json``) et le fichier de la recherche écrit
par scripts/hpo.py, puis produit :

- un tableau comparatif (CSV, Markdown, LaTeX) : erreur, exactitude et F1 macro
  sur le test, moyenne ± écart-type sur les graines ;
- un diagramme en barres de l'erreur de test ;
- par méthode : la matrice de confusion (somme des graines), et pour la graine de
  référence (la graine 0, choisie à l'avance) les courbes précision-rappel et les
  courbes d'apprentissage ;
- la cross-entropie de validation en fonction de ε.

Exemples :
    uv run python scripts/compare.py
    uv run python scripts/compare.py --configs configs/sup_mlp.yaml configs/vat_mlp.yaml
"""

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from vat_mnist import visualize as V
from vat_mnist.search import SearchError, load_search
from vat_mnist.utils import experiment_name, load_config, setup_logging

logger = logging.getLogger("compare")

DEFAULT_CONFIGS = [Path("configs") / f"{m}_{n}.yaml" for n in ("mlp", "cnn")
                   for m in ("sup", "rpt", "vat", "vatent")]
LABELS = {"baseline": "Baseline", "rpt": "RPT", "vat": "VAT", "vat_entmin": "VAT + EntMin"}


def load_results(cfg_path):
    """Config et résultats du test d'une expérience ; None si le test n'a pas été lancé."""
    cfg = load_config(cfg_path)
    results_file = Path(cfg["paths"]["results"]) / f"{Path(cfg_path).stem}.json"
    if not results_file.exists():
        logger.warning("%s absent : lancez scripts/train.py puis scripts/test.py --config %s", results_file, cfg_path)
        return cfg, None
    return cfg, json.loads(results_file.read_text(encoding="utf-8"))


def summary_row(label, summary):
    """Ligne du tableau comparatif pour une expérience."""
    runs = summary["runs"]
    eps = sorted({r["eps"] for r in runs if r["eps"] is not None})
    return {
        "method": label,
        "eps": ", ".join(f"{e:g}" for e in eps) if eps else "-",
        "n_seeds": len(runs),
        **{k: summary[k] for k in ("err_mean", "err_std", "acc_mean", "acc_std",
                                   "f1_macro_mean", "f1_macro_std")},
    }


def reference_run(runs):
    """Réseau montré en exemple : celui de la plus petite graine, choisi sans regarder le test."""
    return min(runs, key=lambda r: r["seed"])


def _pm(mean, std, fmt):
    return f"{mean:{fmt}}" if std is None else f"{mean:{fmt}} ± {std:{fmt}}"


def write_tables(rows, out_dir):
    """Écrit le tableau comparatif en CSV, Markdown et LaTeX ; renvoie les chemins."""
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ["Méthode", "ε", "Graines", "Erreur (%)", "Exactitude (%)", "F1 macro"]
    lines = [[r["method"], r["eps"], str(r["n_seeds"]), _pm(r["err_mean"], r["err_std"], ".2f"),
              _pm(r["acc_mean"], r["acc_std"], ".2f"), _pm(r["f1_macro_mean"], r["f1_macro_std"], ".4f")]
             for r in rows]

    csv_path = out_dir / "comparaison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        columns = ["method", "eps", "n_seeds", "err_mean", "err_std", "acc_mean", "acc_std",
                   "f1_macro_mean", "f1_macro_std"]
        writer.writerow(columns)
        for r in rows:
            writer.writerow([r[k] for k in columns])

    md_path = out_dir / "comparaison.md"
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(line) + " |" for line in lines]
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    tex_path = out_dir / "comparaison.tex"
    tex = [r"\begin{tabular}{lccccc}", r"\hline",
           " & ".join(h.replace("%", r"\%").replace("ε", r"$\varepsilon$") for h in header) + r" \\",
           r"\hline"]
    tex += [" & ".join(c.replace("±", r"$\pm$").replace("%", r"\%") for c in line) + r" \\" for line in lines]
    tex += [r"\hline", r"\end{tabular}"]
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return [csv_path, md_path, tex_path]


def eps_curves(configs):
    """Étape ε de chaque recherche terminée : {méthode: [(eps, ce, terminé)]}.

    ``configs`` : liste ``(chemin, config)``. Une recherche absente, inachevée ou
    faite avec d'autres réglages est ignorée avec un avertissement.
    """
    curves = {}
    for path, cfg in configs:
        if cfg["method"]["name"] == "baseline":
            continue
        method, experiment = cfg["method"]["name"], experiment_name(cfg)
        try:
            saved = load_search(path, cfg, cfg["hpo"]["seed"])[2]
        except SearchError as error:
            logger.warning("Courbe de ε ignorée pour %s : %s", experiment, error)
            continue
        stage = next(e for e in saved["etapes"] if "eps" in e["reglages"])
        points = [(t["valeurs"]["eps"], t["ce"], True) for t in stage["essais"]]
        curves[f"{LABELS.get(method, method)} ({cfg['model']['name'].upper()})"] = points
    return curves


def main():
    """Lit les résultats de chaque config et écrit les tableaux et figures de comparaison."""
    parser = argparse.ArgumentParser(description="Comparaison des méthodes sur le test")
    parser.add_argument("--configs", type=Path, nargs="+", default=DEFAULT_CONFIGS,
                        help="configs des expériences à comparer (défaut : les quatre méthodes, MLP et CNN)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args()
    setup_logging(args.log_level)

    loaded = [(path, *load_results(path)) for path in args.configs]
    cfgs = [cfg for _, cfg, _ in loaded]
    done = [(path, cfg, s) for path, cfg, s in loaded if s is not None]
    paths = cfgs[0]["paths"]
    fig_dir = Path(paths["figures"]) / "comparaison"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path, cfg, summary in done:
        method, network = cfg["method"]["name"], cfg["model"].get("name", "mlp")
        label = f"{LABELS.get(method, method)} ({network.upper()})"
        stem = Path(path).stem
        if stem != experiment_name(cfg):
            label += f" [{stem}]"
        rows.append(summary_row(label, summary))
        runs = summary["runs"]
        reference = reference_run(runs)

        # Matrice de confusion de la méthode : somme des graines.
        cm = np.sum([r["metrics"]["confusion_matrix"] for r in runs], axis=0)
        V.confusion_figure(cm, f"{label} : matrice de confusion (test, {len(runs)} graines)") \
            .savefig(fig_dir / f"{stem}_matrice_confusion.png", dpi=130)
        # Graine de référence : courbes précision-rappel et courbes d'apprentissage.
        probs_file = reference.get("files", {}).get("probs")
        if probs_file and Path(probs_file).exists():
            npz = np.load(probs_file)
            V.pr_curves_figure(npz["y"], npz["probs"],
                               f"{label} : précision-rappel (graine {reference['seed']})") \
                .savefig(fig_dir / f"{stem}_precision_rappel.png", dpi=130)
        V.learning_curves_figure(reference["train_curve"],
                                 title=f"{label} : entraînement (graine {reference['seed']})") \
            .savefig(fig_dir / f"{stem}_courbes.png", dpi=130)

    if rows:
        tables = write_tables(rows, Path(paths["results"]))
        V.comparison_figure(rows).savefig(fig_dir / "erreur_test.png", dpi=130)
        logger.info("Comparaison :")
        logger.info(f"{'méthode':>22} | {'erreur (%)':>15} | {'exactitude (%)':>15} | {'F1 macro':>17}")
        for r in rows:
            logger.info(f"{r['method']:>22} | {_pm(r['err_mean'], r['err_std'], '.2f'):>15} | "
                        f"{_pm(r['acc_mean'], r['acc_std'], '.2f'):>15} | "
                        f"{_pm(r['f1_macro_mean'], r['f1_macro_std'], '.4f'):>17}")
        logger.info("Tableaux écrits : %s", ", ".join(str(t) for t in tables))
    curves = eps_curves([(path, cfg) for path, cfg, _ in loaded])
    if curves:
        V.eps_curve_figure(curves).savefig(fig_dir / "choix_eps.png", dpi=130)
    logger.info("Figures écrites dans %s", fig_dir)


if __name__ == "__main__":
    main()
