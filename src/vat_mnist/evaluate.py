"""Évaluation : précision, matrice de confusion, fichier de résultats de test, courbes.

Format commun des résultats de test, le même pour toutes les méthodes : un fichier
results/<expérience>.csv, une ligne par réseau testé :

    experience,scenario,modele,graine,parametre,valeur,iterations,precision_test,erreur_test
    vat,validation_croisee,graine_0,0,vat.eps,5.0,20000,0.9871,1.29

precision_test est entre 0 et 1, erreur_test en %. summarize() donne la moyenne et
l'écart-type de la précision, par scénario.
"""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures écrites dans des fichiers, sans fenêtre
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from vat_mnist.data import REPO  # noqa: E402

RESULTS_DIR = REPO / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
COLUMNS = ["experience", "scenario", "modele", "graine", "parametre", "valeur", "iterations",
           "precision_test", "erreur_test"]


@torch.no_grad()
def predict(model, x, batch_size=1000):
    """Chiffre prédit pour chaque image (réseau en mode évaluation, puis remis comme avant)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    preds = torch.cat([model(x[i : i + batch_size].to(device)).argmax(1).cpu() for i in range(0, len(x), batch_size)])
    model.train(was_training)
    return preds


def accuracy(model, x, y, batch_size=1000):
    """Proportion d'images bien classées, entre 0 et 1."""
    return (predict(model, x, batch_size) == y).float().mean().item()


def confusion_matrix(model, x, y, n_classes=10):
    """matrice[vrai chiffre, chiffre prédit] = nombre d'images."""
    preds = predict(model, x)
    return torch.bincount(y * n_classes + preds, minlength=n_classes**2).view(n_classes, n_classes)


# ---------------- Fichier de résultats de test ----------------

def results_path(experiment):
    return RESULTS_DIR / f"{experiment}.csv"


def read_results(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _key(row):
    return str(row["scenario"]), str(row["modele"])


def save_result(row, path):
    """Ajoute (ou remplace) la ligne d'un réseau (scénario, modèle) dans le fichier de résultats."""
    path = Path(path)
    rows = [r for r in read_results(path) if _key(r) != _key(row)] + [row]
    rows.sort(key=lambda r: (str(r["scenario"]), str(r["modele"])))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in COLUMNS} for r in rows)


def summarize(path):
    """Par scénario : nombre de réseaux, moyenne et écart-type de la précision de test."""
    by_scenario = {}
    for r in read_results(path):
        by_scenario.setdefault(r["scenario"], []).append(float(r["precision_test"]))
    return {s: {"n": len(acc), "precision_moyenne": statistics.mean(acc),
                "precision_ecart_type": statistics.stdev(acc) if len(acc) > 1 else 0.0}
            for s, acc in sorted(by_scenario.items())}


# ---------------- Courbes ----------------

def plot_curves(history, path, title=""):
    """Courbes d'un entraînement : erreur (%) sur les images étiquetées et, s'il y en a une,
    sur la validation ; pertes à droite. Une erreur de validation qui remonte pendant que
    celle d'apprentissage reste basse signale le sur-apprentissage."""
    it = [h["iteration"] for h in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(it, [100 * (1 - h["precision_train"]) for h in history], label="apprentissage (étiquetées)")
    if "precision_val" in history[0]:
        left.plot(it, [100 * (1 - h["precision_val"]) for h in history], label="validation")
    left.set(xlabel="itération", ylabel="erreur (%)", title="Erreur")
    left.legend()
    left.grid(alpha=0.3)
    right.plot(it, [h["perte_ce"] for h in history], label="entropie croisée (étiquetées)")
    if any(h["perte_vat"] for h in history):
        right.plot(it, [h["perte_vat"] for h in history], label="perte VAT (non étiquetées)")
    right.set(xlabel="itération", ylabel="perte", yscale="log", title="Pertes")
    right.legend()
    right.grid(alpha=0.3)
    fig.suptitle(title)
    _save(fig, path)


def plot_validation(table, path, param="", title=""):
    """Erreur de validation moyenne sur les blocs, au fil des itérations, une courbe par valeur."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for value in dict.fromkeys(r["valeur"] for r in table):
        rows = [r for r in table if r["valeur"] == value]
        ax.errorbar([r["iteration"] for r in rows], [100 * (1 - r["precision_val_moyenne"]) for r in rows],
                    yerr=[100 * r["precision_val_ecart_type"] for r in rows], capsize=3, marker="o",
                    label=f"{param}={value}" if param else "sans réglage")
    ax.set(xlabel="itération", ylabel="erreur de validation moyenne (%)", title=title)
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
