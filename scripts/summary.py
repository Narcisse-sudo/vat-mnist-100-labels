"""Récapitulatif pour le rapport, à partir des résultats déjà calculés (aucun entraînement).

Lit results/<expérience>.csv (test), results/<expérience>_choix.json (validation croisée)
et results/<expérience>_imbriquee.json (validation croisée imbriquée), puis écrit :
    results/<expérience>_recapitulatif.csv   une ligne par scénario
    results/<expérience>_recapitulatif.pdf   le tableau, les points clés et les deux figures (A4)
    results/figures/<expérience>/recapitulatif_test.png        précision de test par scénario
    results/figures/<expérience>/recapitulatif_validation.png  choix de ε sur la validation

    uv run python scripts/summary.py --config configs/vat.yaml
"""

import argparse
import csv
import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from vat_mnist import experiment as X  # noqa: E402
from vat_mnist.evaluate import read_results, results_path  # noqa: E402
from vat_mnist.utils import load_config  # noqa: E402

SCENARIOS = {
    "sans_validation": "1. Sans validation",
    "validation_croisee": "2. Validation croisée",
    "imbriquee": "3. Validation croisée\nimbriquée",
}
# palette de référence (mode clair), validée pour 4 séries voisines
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _join(values):
    """« 5.0 » si toutes les valeurs sont égales, sinon « 5.0 / 8.0 / ... »."""
    values = list(values)
    return values[0] if len(set(values)) == 1 else " / ".join(values)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="fichier de configs/, ex. configs/vat.yaml")
    args = parser.parse_args()
    name = load_config(args.config)["name"]
    rows = read_results(results_path(name))
    if not rows:
        raise SystemExit(f"{results_path(name)} vide : lancer d'abord scripts/test.py")

    # ---------- tableau ----------
    table = []
    for key, label in SCENARIOS.items():
        r = [x for x in rows if x["scenario"] == key]
        if not r:
            continue
        acc = [100 * float(x["precision_test"]) for x in r]
        table.append({
            "scenario": label.replace("\n", " "), "reseaux": len(r),
            "valeurs_eps": _join(x["valeur"] for x in r),
            "iterations": _join(x["iterations"] for x in r),
            "precision_moyenne_pct": statistics.mean(acc),
            "ecart_type_pct": statistics.stdev(acc) if len(acc) > 1 else 0.0,
            "min_pct": min(acc), "max_pct": max(acc),
            "detail_pct": " / ".join(f"{a:.2f}" for a in acc),
        })
    out_csv = X.RESULTS_DIR / f"{name}_recapitulatif.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: round(v, 2) if isinstance(v, float) else v for k, v in t.items()} for t in table)

    nested = X.nested_path(name)
    nested = json.loads(nested.read_text(encoding="utf-8")) if nested.exists() else None

    # ---------- figure 1 : précision de test par scénario ----------
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURFACE)
    style(ax)
    keys = [k for k in SCENARIOS if any(x["scenario"] == k for x in rows)]
    for i, key in enumerate(keys):
        acc = [100 * float(x["precision_test"]) for x in rows if x["scenario"] == key]
        mean = statistics.mean(acc)
        std = statistics.stdev(acc) if len(acc) > 1 else 0.0
        offsets = [(j - (len(acc) - 1) / 2) * 0.06 for j in range(len(acc))]
        ax.scatter([i + o for o in offsets], acc, s=64, color=SERIES[0], edgecolor=SURFACE, linewidth=2,
                   zorder=3, label="un réseau" if i == 0 else None)
        ax.errorbar(i + 0.32, mean, yerr=std, fmt="none", ecolor=INK_2, elinewidth=2, capsize=5, zorder=2)
        ax.hlines(mean, i - 0.22, i + 0.32, color=INK, linewidth=2, zorder=2,
                  label="moyenne ± écart-type" if i == 0 else None)
        ax.text(i + 0.38, mean, f"{mean:.1f} %\n± {std:.1f}", va="center", ha="left", color=INK, fontsize=10)
    ax.set_xticks(range(len(keys)), [SCENARIOS[k] for k in keys], color=INK)
    ax.set_xlim(-0.5, len(keys) - 0.2)
    ax.set_ylabel("précision sur le test (%)", color=INK_2)
    ax.set_title(f"MLP + VAT, 100 étiquettes : précision sur les 10 000 images de test",
                 color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, loc="lower left", labelcolor=INK_2)
    fig.tight_layout()
    fig_dir = X.FIGURES_DIR / name
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "recapitulatif_test.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    # ---------- figure 2 : choix de ε sur la validation (scénario 2) ----------
    choice_file = X.choice_path(name)
    if choice_file.exists():
        choice = json.loads(choice_file.read_text(encoding="utf-8"))
        tab = choice["tableau"]
        fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURFACE)
        style(ax)
        values = list(dict.fromkeys(r["valeur"] for r in tab))
        for color, value in zip(SERIES, values):
            pts = [r for r in tab if r["valeur"] == value]
            it = [r["iteration"] for r in pts]
            acc = [100 * r["precision_val_moyenne"] for r in pts]
            ax.plot(it, acc, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"ε = {value}")
            ax.text(it[-1] + 400, acc[-1], f"ε = {value}", va="center", color=INK, fontsize=10)
        best_it, best_acc = choice["iterations"], 100 * choice["precision_val_moyenne"]
        ax.scatter([best_it], [best_acc], s=180, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=4)
        ax.annotate(f"choisi : ε = {choice['valeur']}, {best_it} itérations ({best_acc:.0f} %)",
                    (best_it, best_acc), xytext=(best_it - 9000, best_acc - 14), color=INK, fontsize=10,
                    arrowprops={"arrowstyle": "-", "color": INK_2})
        ax.set_xlim(0, max(r["iteration"] for r in tab) + 3500)
        ax.set_xlabel("itération", color=INK_2)
        ax.set_ylabel("précision de validation moyenne (%)", color=INK_2)
        ax.set_title("Choix de ε : précision moyenne sur les 5 blocs de validation (20 images chacun)",
                     color=INK, fontsize=12, loc="left")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), labelcolor=INK_2, ncol=4)
        fig.tight_layout()
        fig.savefig(fig_dir / "recapitulatif_validation.png", dpi=200, facecolor=SURFACE)
        plt.close(fig)

    choice = json.loads(choice_file.read_text(encoding="utf-8")) if choice_file.exists() else None
    out_pdf = X.RESULTS_DIR / f"{name}_recapitulatif.pdf"
    write_pdf(out_pdf, name, table, nested, choice, fig_dir)
    print(f"Écrits : {out_csv.name}, {out_pdf.name}, figures dans {fig_dir}")


def _short(joined, sep):
    """« 5.0 / 8.0 / 8.0 » -> « 5.0 ou 8.0 » ; « 7500 / 2500 / 10000 » -> « 2500 à 10000 »."""
    values = sorted(set(joined.split(" / ")), key=float)
    if len(values) == 1:
        return values[0]
    return sep.join([values[0], values[-1]]) if sep == " à " else sep.join(values)


def write_pdf(path, name, table, nested, choice, fig_dir):
    """PDF A4 : page 1 le tableau et les points clés, page 2 les deux figures."""
    a4 = (8.27, 11.69)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=a4, facecolor="white")
        fig.text(0.07, 0.94, f"MLP + VAT sur MNIST avec 100 étiquettes ({name})", fontsize=16, color=INK,
                 weight="bold")
        fig.text(0.07, 0.915, "Précision sur les 10 000 images de test, mesurée une seule fois à la fin",
                 fontsize=11, color=INK_2)

        ax = fig.add_axes([0.07, 0.70, 0.86, 0.18])
        ax.axis("off")
        header = ["Scénario", "Réseaux", "ε", "Itérations", "Précision\nmoyenne", "Écart-\ntype", "Min - max"]
        cells = [[t["scenario"].replace("Validation croisée imbriquée", "Imbriquée"), t["reseaux"],
                  _short(t["valeurs_eps"], " ou "), _short(t["iterations"], " à "),
                  f"{t['precision_moyenne_pct']:.1f} %",
                  f"{t['ecart_type_pct']:.1f}", f"{t['min_pct']:.1f} - {t['max_pct']:.1f}"] for t in table]
        tab = ax.table(cellText=cells, colLabels=header, loc="upper center", cellLoc="center",
                       colWidths=[0.27, 0.08, 0.15, 0.2, 0.1, 0.07, 0.12])
        tab.auto_set_font_size(False)
        tab.set_fontsize(8.5)
        tab.scale(1, 2.1)
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_facecolor("#f1f0ec")
                cell.set_text_props(weight="bold", color=INK)
            elif c == 4:
                cell.set_text_props(weight="bold", color=INK)

        text = ["Détail par réseau (graines 0 à 4 ; blocs externes 0 à 4 pour l'imbriquée), en % :"]
        text += [f"    {t['scenario']} : {t['detail_pct']}" for t in table]
        text += ["", "Les trois scénarios"]
        text += [
            "1. Sans validation : réglages de l'article (ε = 5), appris sur les 100 étiquettes.",
            "2. Validation croisée : ε choisi parmi 1, 2, 5, 8 et le nombre d'itérations, sur 5 blocs",
            "    (80 images apprises, 20 en validation) ; puis réapprentissage sur les 100 étiquettes.",
            "3. Validation croisée imbriquée : pour chaque bloc mis de côté, le choix du 2 est refait sur les",
            "    4 autres blocs seulement, puis on mesure sur le bloc mis de côté. Version allégée",
            "    (3 valeurs de ε, 10 000 itérations) ; ses réseaux n'ont vu que 80 étiquettes.",
            "", "Points clés",
        ]
        if choice:
            text.append(f"- La validation a choisi ε = {choice['valeur']} et {choice['iterations']} itérations "
                        f"({100 * choice['precision_val_moyenne']:.0f} % en validation), la valeur de l'article :")
            text.append("   les scénarios 1 et 2 donnent donc presque le même résultat.")
        text += [
            "- 3 tirages sur 5 atteignent environ 97,5 % ; les tirages 3 et 4 tombent à 86 % et 91-93 %,",
            "   d'où un écart-type élevé : VAT est sensible au choix des 100 images étiquetées.",
        ]
        if nested:
            eps = [str(r["valeur"]) for _, r in sorted(nested["blocs_externes"].items())]
            text += [
                f"- Imbriquée : {100 * nested['precision_moyenne']:.1f} % ± {100 * nested['precision_ecart_type']:.1f} % "
                "sur les blocs mis de côté (jamais utilisés pour choisir),",
                f"   cohérent avec le test. ε choisi selon le bloc : {', '.join(eps)} : avec si peu d'images,",
                "   le choix de ε n'est pas stable.",
            ]
        fig.text(0.07, 0.74, "\n".join(text), fontsize=9.5, color=INK, va="top", linespacing=1.55)
        pdf.savefig(fig)
        plt.close(fig)

        images = [p for p in (fig_dir / "recapitulatif_test.png", fig_dir / "recapitulatif_validation.png")
                  if p.exists()]
        fig = plt.figure(figsize=a4, facecolor="white")
        for k, image in enumerate(images):
            ax = fig.add_axes([0.05, 0.52 - 0.47 * k, 0.9, 0.44])
            ax.imshow(plt.imread(image))
            ax.axis("off")
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
