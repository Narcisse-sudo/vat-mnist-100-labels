"""Évaluation : erreur et cross-entropie, métriques de classification, phase de test."""

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.tensorboard import SummaryWriter

from vat_mnist import data as D
from vat_mnist import visualize as V
from vat_mnist.models import build_model, flat_input

logger = logging.getLogger(__name__)

DIGITS = list(range(10))


def snapshot_dir(checkpoint_path):
    """Dossier des instantanés d'un entraînement : ``<nom>_snapshots`` à côté du point de reprise."""
    checkpoint_path = Path(checkpoint_path)
    return checkpoint_path.with_name(f"{checkpoint_path.stem}_snapshots")


def evaluate(model, x, y, batch_size=1000):
    """Cross-entropy moyenne et taux d'erreur d'un modèle sur un jeu labellisé.

    Le modèle est évalué en mode ``eval()`` (bruit gaussien coupé, BatchNorm sur
    ses statistiques mémorisées), sans calcul de gradient, puis remis dans le
    mode où il se trouvait avant l'appel.

    Parameters
    ----------
    model : torch.nn.Module
        Classifieur renvoyant des logits de forme (B, C).
    x : torch.Tensor
        Images, de forme (N, 784).
    y : torch.Tensor
        Labels, de forme (N,).
    batch_size : int, optional
        Nombre d'images passées dans le modèle à la fois (défaut : 1000).

    Returns
    -------
    dict
        ``"ce"`` : cross-entropy moyenne sur les N images ;
        ``"err"`` : proportion d'images mal classées, entre 0 et 1.
    """

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device


    total_ce, n_errors = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i : i + batch_size].to(device)
            yb = y[i : i + batch_size].to(device)
            logits = model(xb)
            total_ce += F.cross_entropy(logits, yb, reduction="sum").item()
            n_errors += (logits.argmax(dim=1) != yb).sum().item()


    model.train(was_training)

    n = len(x)
    return {"ce": total_ce / n, "err": n_errors / n}


def predict_proba(model, x, batch_size=1000):
    """Probabilités prédites p(y|x) pour toutes les images, en mode évaluation.

    Parameters
    ----------
    model : torch.nn.Module
        Classifieur renvoyant des logits de forme (B, C).
    x : torch.Tensor
        Images, de forme (N, 784).
    batch_size : int, optional
        Nombre d'images passées dans le modèle à la fois 

    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            probs.append(F.softmax(model(x[i : i + batch_size].to(device)), dim=1).cpu())
    model.train(was_training)
    return torch.cat(probs)


def classification_metrics(y_true, probs):
    """Métriques de classification à partir des probabilités prédites.

    Parameters
    ----------
    y_true : torch.Tensor or array-like
        Vrais chiffres, de forme (N,).
    probs : torch.Tensor or array-like
        Probabilités prédites, de forme (N, 10).

    Returns
    -------
    dict
        ``acc`` et ``err`` (exactitude et taux d'erreur), ``precision_macro``,
        ``recall_macro``, ``f1_macro`` et ``ap_macro`` (moyennes sur les 10
        chiffres), ``per_class`` (précision, rappel, F1, average precision et
        effectif de chaque chiffre) et ``confusion_matrix`` (10 × 10, lignes =
        vrai chiffre, colonnes = chiffre prédit).
    """
    y, p = np.asarray(y_true), np.asarray(probs)
    pred = p.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=DIGITS, zero_division=0
    )
    ap = [float(average_precision_score(y == c, p[:, c])) for c in DIGITS]
    acc = float((pred == y).mean())
    return {
        "acc": acc,
        "err": 1.0 - acc,
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "ap_macro": float(np.mean(ap)),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "ap": ap,
            "support": support.tolist(),
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=DIGITS).tolist(),
    }


def test_model(checkpoint_path, device="cpu", log_dir=None, out_dir=None, figures_dir=None):
    """Phase de test : évalue un modèle entraîné sur les 10 000 images du test officiel.

    1. Le modèle final est recréé à partir de son point de reprise (poids et
       hyperparamètres enregistrés par ``train_run``) ; un entraînement non
       terminé est refusé.
    2. **Courbe de test** : chaque instantané enregistré pendant l'entraînement
       (``train_run(snapshot_every=...)``), puis le modèle final, est évalué sur
       le test. 
    3. **Métriques** du modèle final : exactitude, erreur, précision, rappel,
       F1, average precision, matrice de confusion.

    Parameters
    ----------
    checkpoint_path : str or pathlib.Path
        Point de reprise final écrit par ``train_run``.
    device : str or torch.device, optional
        Machine de calcul : ``"cpu"`` ou ``"cuda"`` (défaut : ``"cpu"``).
    log_dir : str or pathlib.Path, optional
        Dossier TensorBoard de l'entraînement : la courbe de test et les figures
        y sont ajoutées, à côté des courbes d'entraînement. Rien si None.
    out_dir : str or pathlib.Path, optional
        Dossier où enregistrer les probabilités prédites sur le test
        (``<nom>_test_probs.npz``), pour tracer d'autres figures plus tard.
    figures_dir : str or pathlib.Path, optional
        Dossier où enregistrer les figures PNG du modèle (``<nom>/...``).

    Returns
    -------
    dict
        Hyperparamètres du modèle (``method``, ``eps``, ``seed``, ...),
        ``test_ce``, ``test_err``, ``test_acc``, ``test_f1_macro``, ``metrics``
        (toutes les métriques), ``test_curve``, ``train_curve`` et ``files``
        (fichiers écrits).

    Raises
    ------
    ValueError
        Si l'entraînement enregistré n'est pas terminé.
    """
    checkpoint_path = Path(checkpoint_path)
    name = checkpoint_path.stem
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = ckpt["config"]
    n_updates = config["n_updates"]
    if ckpt["step"] != n_updates:
        raise ValueError(
            f"{checkpoint_path} : entraînement non terminé "
            f"(pas {ckpt['step']} sur {n_updates})"
        )

    model_name = config.get("model_name", "mlp")
    model = build_model(model_name, layer_sizes=config["layer_sizes"], noise_std=config["noise_std"],
                        dropout=config["dropout"]).to(device)
    data = D.load_data(seed=config["seed"], flatten=flat_input(model_name), include_test=True)
    x_test, y_test = data["x_test"], data["y_test"]

    # Courbe de test : instantanés intermédiaires, puis modèle final.
    test_curve = []
    snapshots = sorted(snapshot_dir(checkpoint_path).glob("step_*.pt"))
    for path in snapshots:
        snap = torch.load(path, map_location=device, weights_only=True)
        if snap["step"] >= n_updates:
            continue  # le modèle final est évalué ci-dessous
        model.load_state_dict(snap["model"])
        m = evaluate(model, x_test, y_test)
        test_curve.append({"step": snap["step"], "ce": m["ce"], "err": m["err"], "acc": 1 - m["err"]})

    model.load_state_dict(ckpt["model"])
    final = evaluate(model, x_test, y_test)
    probs = predict_proba(model, x_test)
    metrics = classification_metrics(y_test, probs)
    test_curve.append({"step": n_updates, "ce": final["ce"], "err": final["err"], "acc": 1 - final["err"]})
    logger.info("Test de %s sur %d images : err = %.2f %% | acc = %.2f %% | F1 macro = %.4f | "
                "ce = %.4f | courbe de test sur %d points",
                checkpoint_path, len(x_test), 100 * final["err"], 100 * metrics["acc"],
                metrics["f1_macro"], final["ce"], len(test_curve))

    files = {}
    train_curve = ckpt.get("train_curve", [])
    semi = config["method"] != "baseline"
    figures = {
        "matrice_confusion": lambda: V.confusion_figure(
            metrics["confusion_matrix"], f"{name} : matrice de confusion (test)"),
        "precision_rappel": lambda: V.pr_curves_figure(
            y_test.numpy(), probs.numpy(), f"{name} : courbes précision-rappel (test)"),
        "courbes": lambda: V.learning_curves_figure(
            train_curve, test_curve, title=f"{name} : entraînement et test"),
        "erreurs_test": lambda: _errors_figure(x_test, y_test, probs, name),
    }
    if semi:
        figures["perturbations"] = lambda: V.perturbation_figure(
            model, x_test[:6].to(device), config["eps"], config["xi"],
            n_power=0 if config["method"] == "rpt" else 1, labels=y_test[:6],
            title=f"{name} : perturbations (images de test)")

    # TensorBoard : courbe de test à côté des courbes d'entraînement.
    if log_dir is not None:
        log_dir = Path(log_dir)
        for old in log_dir.glob("*.test"):  # relancer le test remplace l'ancienne courbe
            old.unlink()
        writer = SummaryWriter(log_dir, filename_suffix=".test")
        for point in test_curve:
            writer.add_scalar("erreur/test", point["err"], point["step"])
            writer.add_scalar("exactitude/test", point["acc"], point["step"])
            writer.add_scalar("ce/test", point["ce"], point["step"])
        for key in ("matrice_confusion", "precision_rappel", "erreurs_test"):
            writer.add_figure(f"test/{key}", figures[key](), n_updates)
        writer.close()
        files["tensorboard"] = str(log_dir)

    # Probabilités prédites, pour d'autres figures sans retester.
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        probs_file = out_dir / f"{name}_test_probs.npz"
        np.savez_compressed(probs_file, probs=probs.numpy(), y=y_test.numpy())
        files["probs"] = str(probs_file)

    # Figures .
    if figures_dir is not None:
        fig_dir = Path(figures_dir) / name
        fig_dir.mkdir(parents=True, exist_ok=True)
        for key, make in figures.items():
            path = fig_dir / f"{key}.png"
            make().savefig(path, dpi=130)
            files[key] = str(path)
        curves = fig_dir / "courbes.json"
        curves.write_text(json.dumps({"train_curve": train_curve, "test_curve": test_curve}, indent=1),
                          encoding="utf-8")
        files["courbes_json"] = str(curves)
        logger.info("Figures du test écrites dans %s", fig_dir)

    return {
        **config,
        "test_ce": final["ce"],
        "test_err": final["err"],
        "test_acc": metrics["acc"],
        "test_f1_macro": metrics["f1_macro"],
        "metrics": metrics,
        "test_curve": test_curve,
        "train_curve": train_curve,
        "files": files,
    }


def _errors_figure(x_test, y_test, probs, name, n=32):
    """Grille des premières images de test mal classées (au plus ``n``)."""
    wrong = (probs.argmax(dim=1) != y_test).nonzero().flatten()[:n]
    if len(wrong) == 0:
        wrong = torch.arange(min(n, len(y_test)))
    return V.prediction_grid(x_test[wrong], probs[wrong], y_test[wrong],
                             title=f"{name} : images de test mal classées ({len(wrong)} premières)")
