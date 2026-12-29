"""Comparaison des méthodes : tableaux et figures à partir des résultats du test.

Lit, pour chaque config, le fichier de résultats écrit par scripts/test.py
(``<paths.results>/<nom de la config>.json``) et le fichier de la recherche écrit
par scripts/hpo.py, puis produit :

- un tableau comparatif (CSV, Markdown, LaTeX) : erreur, exactitude et F1 macro
  sur le test, moyenne ± écart-type sur les graines ; un pour tous les réseaux
  (``comparaison``) et un par réseau (``comparaison_mlp``, ``comparaison_cnn``) ;
- les variantes (``VARIANTS``) dans un tableau à part, ``comparaison_variantes`` ;
- l'erreur de chaque graine (``erreurs_par_graine``) et les images ratées selon le
  vrai chiffre (``erreurs_par_chiffre``) ;
- un diagramme en barres de l'erreur de test, pour tous les réseaux et par réseau ;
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

# Configs du test final, dans l'ordre des tableaux (voir docs/decisions_rpt.md).
DEFAULT_CONFIGS = [Path("configs") / name for name in (
    "sup_mlp.yaml", "regularisation/sup_mlp_deformations.yaml", "rpt_mlp_iter.yaml", "rpt_mlp.yaml",
    "vat_mlp.yaml", "vatent_mlp.yaml",
    "sup_cnn.yaml", "regularisation/sup_cnn_decalage_faible.yaml", "rpt_cnn_large.yaml",
    "vat_cnn.yaml", "vatent_cnn.yaml")]
LABELS = {"baseline": "Baseline", "rpt": "RPT", "vat": "VAT", "vat_entmin": "VAT + EntMin"}
# Noms des configs dont le nom de la méthode ne suffit pas.
CONFIG_LABELS = {"sup_mlp_deformations": "Baseline + déformations", "sup_cnn_decalage_faible": "Baseline + décalage",
                 "rpt_mlp_iter": "RPT", "rpt_cnn_large": "RPT", "rpt_mlp": "RPT, version longue"}
VARIANTS = {"rpt_mlp"}  # présentées à part, jamais dans le tableau principal
# Grille de ε faite en deux recherches : config du test → config de la première grille.
FIRST_EPS_GRID = {"rpt_cnn_large": "rpt_cnn.yaml"}


def load_results(cfg_path):
    """Config et résultats du test d'une expérience ; None si le test n'a pas été lancé."""
    cfg = load_config(cfg_path)
    results_file = Path(cfg["paths"]["results"]) / f"{Path(cfg_path).stem}.json"
    if not results_file.exists():
        logger.warning("%s absent : lancez scripts/train.py puis scripts/test.py --config %s", results_file, cfg_path)
        return cfg, None
    return cfg, json.loads(results_file.read_text(encoding="utf-8"))


def config_label(cfg_path, cfg):
    """Nom d'une expérience dans les tableaux et les figures, par exemple ``VAT (MLP)``."""
    stem, method = Path(cfg_path).stem, cfg["method"]["name"]
    network = cfg["model"].get("name", "mlp").upper()
    if stem in CONFIG_LABELS:
        return f"{CONFIG_LABELS[stem]} ({network})"
    label = f"{LABELS.get(method, method)} ({network})"
    return label if stem == experiment_name(cfg) else f"{label} [{stem}]"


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


def seed_table(results):
    """Erreur de test (%) de chaque graine : ``(en-tête, lignes)``. ``results`` : ``[(nom, runs)]``."""
    seeds = sorted({r["seed"] for _, runs in results for r in runs})
    lines = []
    for label, runs in results:
        errors = {r["seed"]: f"{100 * r['test_err']:.2f}" for r in runs}
        lines.append([label] + [errors.get(s, "-") for s in seeds])
    return ["Méthode"] + [f"Graine {s}" for s in seeds], lines


def digit_table(results, n_confusions=3):
    """Images ratées selon le vrai chiffre, moyenne des graines : ``(en-tête, lignes)``.

    La dernière colonne donne les confusions les plus fréquentes : vrai chiffre → chiffre prédit
    (nombre moyen d'images).
    """
    lines = []
    for label, runs in results:
        wrong = np.mean([r["metrics"]["confusion_matrix"] for r in runs], axis=0)
        np.fill_diagonal(wrong, 0)
        order = np.argsort(-wrong, axis=None, kind="stable")[:n_confusions]
        pairs = [(*np.unravel_index(i, wrong.shape), wrong.flat[i]) for i in order if wrong.flat[i] > 0]
        lines.append([label] + [f"{v:.1f}" for v in wrong.sum(axis=1)] + [f"{wrong.sum():.1f}"]
                     + [" ; ".join(f"{t} → {p} ({n:.1f})" for t, p, n in pairs)])
    return ["Méthode"] + [str(d) for d in V.DIGITS] + ["Total", "Confusions principales"], lines


def write_plain_table(header, lines, out_dir, name):
    """Écrit un tableau déjà mis en forme en CSV et Markdown ; renvoie les chemins."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out_dir / f"{name}.csv", out_dir / f"{name}.md"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *lines])
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(line) + " |" for line in lines]
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return [csv_path, md_path]


def write_tables(rows, out_dir, name="comparaison"):
    """Écrit un tableau comparatif en CSV, Markdown et LaTeX ; renvoie les chemins."""
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ["Méthode", "ε", "Graines", "Erreur (%)", "Exactitude (%)", "F1 macro"]
    lines = [[r["method"], r["eps"], str(r["n_seeds"]), _pm(r["err_mean"], r["err_std"], ".2f"),
              _pm(r["acc_mean"], r["acc_std"], ".2f"), _pm(r["f1_macro_mean"], r["f1_macro_std"], ".4f")]
             for r in rows]

    csv_path = out_dir / f"{name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        columns = ["method", "eps", "n_seeds", "err_mean", "err_std", "acc_mean", "acc_std",
                   "f1_macro_mean", "f1_macro_std"]
        writer.writerow(columns)
        for r in rows:
            writer.writerow([r[k] for k in columns])

    md_path = out_dir / f"{name}.md"
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(line) + " |" for line in lines]
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    tex_path = out_dir / f"{name}.tex"
    tex = [r"\begin{tabular}{lccccc}", r"\hline",
           " & ".join(h.replace("%", r"\%").replace("ε", r"$\varepsilon$") for h in header) + r" \\",
           r"\hline"]
    tex += [" & ".join(c.replace("±", r"$\pm$").replace("%", r"\%") for c in line) + r" \\" for line in lines]
    tex += [r"\hline", r"\end{tabular}"]
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return [csv_path, md_path, tex_path]


def eps_curves(configs):
    """Étape ε de chaque recherche terminée : {réseau: {méthode: [(eps, ce, terminé)]}}.

    ``configs`` : liste ``(chemin, config)``. Une recherche absente, inachevée ou
    faite avec d'autres réglages est ignorée avec un avertissement. Deux recherches
    de la même méthode sur le même réseau sont réunies dans une seule courbe.
    """
    curves = {}
    for path, cfg in configs:
        if cfg["method"]["name"] == "baseline" or cfg["train"]["eps"] is not None:
            continue  # pas de ε, ou ε fixé dans la config : pas de recherche à lire
        method, experiment = cfg["method"]["name"], experiment_name(cfg)
        try:
            saved = load_search(path, cfg, cfg["hpo"]["seed"])[2]
        except SearchError as error:
            logger.warning("Courbe de ε ignorée pour %s : %s", experiment, error)
            continue
        stage = next(e for e in saved["etapes"] if "eps" in e["reglages"])
        points = [(t["valeurs"]["eps"], t["ce"], True) for t in stage["essais"]]
        label = CONFIG_LABELS.get(Path(path).stem, LABELS.get(method, method))
        network = curves.setdefault(cfg["model"]["name"].upper(), {})
        network[label] = sorted(network.get(label, []) + points)
    return curves


def main():
    """Lit les résultats de chaque config et écrit les tableaux et figures de comparaison."""
    parser = argparse.ArgumentParser(description="Comparaison des méthodes sur le test")
    parser.add_argument("--configs", type=Path, nargs="+", default=DEFAULT_CONFIGS,
                        help="configs des expériences à comparer (défaut : les onze configs du test final)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args()
    setup_logging(args.log_level)

    loaded = [(path, *load_results(path)) for path in args.configs]
    cfgs = [cfg for _, cfg, _ in loaded]
    done = [(path, cfg, s) for path, cfg, s in loaded if s is not None]
    paths = cfgs[0]["paths"]
    fig_dir = Path(paths["figures"]) / "comparaison"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows, variants, by_network, results = [], [], {}, []
    for path, cfg, summary in done:
        label, stem = config_label(path, cfg), Path(path).stem
        row, runs = summary_row(label, summary), summary["runs"]
        results.append((label, runs))
        if stem in VARIANTS:
            variants.append(row)
        else:
            rows.append(row)
            by_network.setdefault(cfg["model"].get("name", "mlp"), []).append(row)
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

    if results:
        out_dir = Path(paths["results"])
        tables = write_plain_table(*seed_table(results), out_dir, "erreurs_par_graine")
        tables += write_plain_table(*digit_table(results), out_dir, "erreurs_par_chiffre")
        if variants:
            tables += write_tables(variants, out_dir, "comparaison_variantes")
        if rows:
            tables += write_tables(rows, out_dir)
            V.comparison_figure(rows).savefig(fig_dir / "erreur_test.png", dpi=130)
        for network, network_rows in by_network.items():
            tables += write_tables(network_rows, out_dir, f"comparaison_{network}")
            V.comparison_figure(network_rows).savefig(fig_dir / f"erreur_test_{network}.png", dpi=130)
        logger.info("Comparaison :")
        logger.info(f"{'méthode':>29} | {'erreur (%)':>15} | {'exactitude (%)':>15} | {'F1 macro':>17}")
        for r in rows + variants:
            logger.info(f"{r['method']:>29} | {_pm(r['err_mean'], r['err_std'], '.2f'):>15} | "
                        f"{_pm(r['acc_mean'], r['acc_std'], '.2f'):>15} | "
                        f"{_pm(r['f1_macro_mean'], r['f1_macro_std'], '.4f'):>17}")
        logger.info("Tableaux écrits : %s", ", ".join(str(t) for t in tables))
    searches = [(path, cfg) for path, cfg, _ in loaded]
    first_grids = [Path(path).with_name(FIRST_EPS_GRID[Path(path).stem]) for path, _ in searches
                   if Path(path).stem in FIRST_EPS_GRID]
    curves = eps_curves(searches + [(path, load_config(path)) for path in first_grids])
    if curves:
        V.eps_curve_figure(curves).savefig(fig_dir / "choix_eps.png", dpi=130)
    logger.info("Figures écrites dans %s", fig_dir)


if __name__ == "__main__":
    main()
