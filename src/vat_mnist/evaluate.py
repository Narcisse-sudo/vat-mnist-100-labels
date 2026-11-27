"""Évaluation : erreur de test, matrice de confusion.

Format commun des résultats, le même pour toutes les méthodes : un fichier
results/<expérience>.csv, une ligne par graine (tirage des 100 labels) :

    experience,graine,precision_test,erreur_test,iterations,duree_s
    vat,0,0.9871,1.29,50000,1234.5

precision_test est entre 0 et 1, erreur_test en %. summarize() donne la moyenne
et l'écart-type sur les graines.
"""

import csv
import statistics
from pathlib import Path

import torch

from vat_mnist.data import REPO

RESULTS_DIR = REPO / "results"
COLUMNS = ["experience", "graine", "precision_test", "erreur_test", "iterations", "duree_s"]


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


def results_path(experiment):
    return RESULTS_DIR / f"{experiment}.csv"


def save_result(row, path):
    """Ajoute (ou remplace) la ligne d'une graine dans le fichier de résultats."""
    path = Path(path)
    rows = [r for r in read_results(path) if int(r["graine"]) != int(row["graine"])] if path.exists() else []
    rows = sorted(rows + [row], key=lambda r: int(r["graine"]))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r[k] for k in COLUMNS} for r in rows)


def read_results(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(path):
    """Moyenne et écart-type de la précision de test sur les graines d'un fichier de résultats."""
    acc = [float(r["precision_test"]) for r in read_results(path)]
    std = statistics.stdev(acc) if len(acc) > 1 else 0.0
    return {"n_graines": len(acc), "precision_moyenne": statistics.mean(acc), "precision_ecart_type": std}
