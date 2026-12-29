"""Figures : prédictions, perturbations, matrices de confusion, courbes
précision-rappel, courbes d'apprentissage et comparaisons entre méthodes.

"""

import math

import numpy as np
import torch
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, precision_recall_curve

from vat_mnist.losses import _l2_normalize, kl_logits

DIGITS = list(range(10))


def _as_images(x):
    """Images (N, 28, 28) en tableau NumPy, que x soit de forme (N, 784) ou (N, 1, 28, 28)."""
    return x.detach().cpu().reshape(-1, 28, 28).numpy()


def _probs(model, x):
    """Probabilités prédites en mode évaluation, sans gradient."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    model.train(was_training)
    return probs.cpu()


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def prediction_grid(images, probs, labels=None, n_cols=8, title=None):
    """Grille d'images avec le chiffre prédit et sa probabilité.

    Avec ``labels``, le titre est vert si la prédiction est juste et rouge
    sinon (avec le vrai chiffre) ; sans labels (images non labellisées), il est
    noir.

    Parameters
    ----------
    images : torch.Tensor
        Images, de forme (N, 784) ou (N, 1, 28, 28), pixels dans [0, 1].
    probs : torch.Tensor
        Probabilités prédites, de forme (N, 10).
    labels : torch.Tensor, optional
        Vrais chiffres, de forme (N,).
    n_cols : int, optional
        Nombre d'images par ligne (défaut : 8).
    title : str, optional
        Titre de la figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    images, probs = _as_images(images), probs.detach().cpu()
    conf, pred = probs.max(dim=1)
    n_rows = max(1, math.ceil(len(images) / n_cols))
    fig = Figure(figsize=(1.3 * n_cols, 1.5 * n_rows + 0.4), layout="constrained")
    axes = fig.subplots(n_rows, n_cols, squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= len(images):
            continue
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=1)
        text, color = f"{pred[i].item()} ({conf[i].item():.0%})", "black"
        if labels is not None:
            ok = pred[i].item() == labels[i].item()
            color = "green" if ok else "red"
            text += "" if ok else f" ≠ {labels[i].item()}"
        ax.set_title(text, color=color, fontsize=9)
    if title:
        fig.suptitle(title)
    return fig


def virtual_adversarial_perturbation(model, x, eps, xi=1e-2, n_power=1, seed=0):
    """Perturbation de norme ``eps`` dans la direction la plus sensible du modèle.

    Même itération de puissance que la LDS, mais en mode évaluation (sans
    bruit, BatchNorm sur ses statistiques mémorisées) et avec un générateur
    aléatoire à part. Avec ``n_power=0``, la direction est aléatoire (RPT).

    Parameters
    ----------
    model : torch.nn.Module
        Classifieur renvoyant des logits.
    x : torch.Tensor
        Lot d'images : (B, 784) ou (B, 1, 28, 28).
    eps : float
        Norme L2 de la perturbation, pour chaque image.
    xi : float, optional
        Pas des différences finies (défaut : 1e-2).
    n_power : int, optional
        Nombre d'itérations de puissance (défaut : 1).
    seed : int, optional
        Graine de la direction de départ (défaut : 0).

    Returns
    -------
    torch.Tensor
        Perturbation r, de même forme que ``x``.
    """
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=x.device).manual_seed(seed)
    with torch.no_grad():
        p_logit = model(x)
    d = _l2_normalize(torch.randn(x.shape, generator=generator, device=x.device))
    for _ in range(n_power):
        d.requires_grad_(True)
        kl = kl_logits(p_logit, model(x + xi * d))
        d = _l2_normalize(torch.autograd.grad(kl, d)[0])  # gradient par rapport à d seulement
    model.train(was_training)
    return eps * d.detach()


def perturbation_figure(model, x, eps, xi=1e-2, n_power=1, labels=None, title=None):
    """Pour chaque image : x, la perturbation r et x + r, avec les prédictions.

    La perturbation est affichée en bleu (pixels assombris) et rouge (pixels
    éclaircis), à une échelle propre à chaque image pour être visible. Le titre
    de x + r est rouge si la prédiction a changé.

    Parameters
    ----------
    model : torch.nn.Module
        Classifieur renvoyant des logits.
    x : torch.Tensor
        Images : (B, 784) ou (B, 1, 28, 28).
    eps, xi, n_power : float, float, int
        Réglages de la perturbation (voir ``virtual_adversarial_perturbation``).
    labels : torch.Tensor, optional
        Vrais chiffres, affichés sous l'image d'origine.
    title : str, optional
        Titre de la figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    r = virtual_adversarial_perturbation(model, x, eps, xi, n_power)
    p_clean, p_adv = _probs(model, x), _probs(model, x + r)
    images, r_img, adv = _as_images(x), _as_images(r), _as_images(x + r)
    fig = Figure(figsize=(6, 2 * len(images) + 0.4), layout="constrained")
    axes = fig.subplots(len(images), 3, squeeze=False)
    for i in range(len(images)):
        c_clean, y_clean = p_clean[i].max(dim=0)
        c_adv, y_adv = p_adv[i].max(dim=0)
        vmax = float(np.abs(r_img[i]).max()) or 1.0
        axes[i, 0].imshow(images[i], cmap="gray", vmin=0, vmax=1)
        truth = f" (vrai {labels[i].item()})" if labels is not None else ""
        axes[i, 0].set_title(f"x : {y_clean.item()} ({c_clean.item():.0%}){truth}", fontsize=9)
        axes[i, 1].imshow(r_img[i], cmap="seismic", vmin=-vmax, vmax=vmax)
        axes[i, 1].set_title(f"r (‖r‖ = {eps:g})", fontsize=9)
        axes[i, 2].imshow(np.clip(adv[i], 0, 1), cmap="gray", vmin=0, vmax=1)
        color = "red" if y_adv.item() != y_clean.item() else "black"
        axes[i, 2].set_title(f"x + r : {y_adv.item()} ({c_adv.item():.0%})", fontsize=9, color=color)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(title or ("direction adverse (VAT)" if n_power > 0 else "direction aléatoire (RPT)"))
    return fig


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #
def confusion_figure(cm, title=None):
    """Matrice de confusion : lignes = vrai chiffre, colonnes = chiffre prédit.

    Les couleurs donnent la proportion de chaque ligne (rappel par chiffre) et
    les cases affichent le nombre d'images.

    Parameters
    ----------
    cm : array-like
        Matrice 10 × 10 des effectifs.
    title : str, optional
        Titre de la figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    cm = np.asarray(cm)
    rates = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig = Figure(figsize=(6.5, 5.5), layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if rates[i, j] > 0.5 else "black")
    ax.set_xticks(DIGITS)
    ax.set_yticks(DIGITS)
    ax.set_xlabel("chiffre prédit")
    ax.set_ylabel("vrai chiffre")
    fig.colorbar(im, ax=ax, label="proportion de la ligne")
    ax.set_title(title or "Matrice de confusion")
    return fig


def pr_curves_figure(y_true, probs, title=None):
    """Courbes précision-rappel, une par chiffre (chiffre contre tous les autres).

    Parameters
    ----------
    y_true : array-like
        Vrais chiffres, de forme (N,).
    probs : array-like
        Probabilités prédites, de forme (N, 10).
    title : str, optional
        Titre de la figure.

    Returns
    -------
    matplotlib.figure.Figure
        La légende donne l'aire sous chaque courbe (average precision, AP).
    """
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    fig = Figure(figsize=(6.5, 5.5), layout="constrained")
    ax = fig.subplots()
    for c in DIGITS:
        precision, recall, _ = precision_recall_curve(y_true == c, probs[:, c])
        ap = average_precision_score(y_true == c, probs[:, c])
        ax.plot(recall, precision, label=f"{c} (AP {ap:.3f})", linewidth=1.2)
    ax.set_xlabel("rappel")
    ax.set_ylabel("précision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax.set_title(title or "Courbes précision-rappel (test)")
    return fig


def learning_curves_figure(train_curve, test_curve=None, val_curve=None, title=None):
    """Erreur et cross-entropie en fonction du pas : entraînement, validation, test.

    Parameters
    ----------
    train_curve : list of dict
        Évaluations sur les images labellisées d'entraînement
        (``{"step", "train_err", "train_ce", ...}``), enregistrées par ``train_run``.
    test_curve : list of dict, optional
        Évaluations sur le test (``{"step", "err", "ce"}``), si l'on en dispose. Les
        scripts du projet n'en passent pas : le test ne sert qu'au réseau final.
    val_curve : list of dict, optional
        Évaluations sur le bloc de validation (``{"step", "err", "ce"}``).
    title : str, optional
        Titre de la figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = Figure(figsize=(11, 4), layout="constrained")
    ax_err, ax_ce = fig.subplots(1, 2)
    series = [("entraînement (labels)", train_curve, "train_err", "train_ce", "-")]
    if val_curve:
        series.append(("validation", val_curve, "err", "ce", "--"))
    if test_curve:
        series.append(("test", test_curve, "err", "ce", "-o"))
    for name, curve, err_key, ce_key, style in series:
        steps = [p["step"] for p in curve]
        ax_err.plot(steps, [100 * p[err_key] for p in curve], style, label=name, markersize=4)
        ax_ce.plot(steps, [p[ce_key] for p in curve], style, label=name, markersize=4)
    ax_err.set_ylabel("erreur (%)")
    ax_ce.set_ylabel("cross-entropie")
    ax_ce.set_yscale("log")
    for ax in (ax_err, ax_ce):
        ax.set_xlabel("pas d'entraînement")
        ax.grid(alpha=0.3)
        ax.legend()
    if title:
        fig.suptitle(title)
    return fig


# --------------------------------------------------------------------------- #
# Comparaisons entre méthodes
# --------------------------------------------------------------------------- #
def comparison_figure(rows, metric="err", ylabel="erreur de test (%)", title=None):
    """Diagramme en barres d'une métrique par méthode (moyenne ± écart-type).

    Parameters
    ----------
    rows : list of dict
        Une entrée par méthode : ``{"method", "<metric>_mean", "<metric>_std"}``,
        valeurs en pourcentage.
    metric : str, optional
        Préfixe de la métrique (défaut : ``"err"``).
    ylabel, title : str, optional
        Légendes de la figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = Figure(figsize=(max(6.5, 1.2 * len(rows)), 4), layout="constrained")
    ax = fig.subplots()
    names = [r["method"].replace(" + ", " +\n").replace(" (", "\n(") for r in rows]
    means = [r[f"{metric}_mean"] for r in rows]
    stds = [r[f"{metric}_std"] or 0.0 for r in rows]
    bars = ax.bar(names, means, yerr=stds, capsize=6, color="tab:blue", alpha=0.8)
    ax.bar_label(bars, labels=[f"{m:.2f}" for m in means], padding=3, fontsize=9)
    ax.margins(y=0.1)  # place pour la valeur au-dessus de la plus haute barre
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(title or "Comparaison des méthodes (moyenne ± écart-type)")
    return fig


def eps_curve_figure(panels, title=None):
    """Cross-entropie de validation (validation croisée) en fonction de ε, un graphique par réseau.

    L'axe vertical est logarithmique, sauf sous 0,001 où il est linéaire, pour garder
    les pertes nulles. L'étoile marque le ε de plus faible perte, celui que la recherche retient.

    Parameters
    ----------
    panels : dict
        ``{réseau: {méthode: [(eps, ce_moyenne, terminé), ...]}}`` ; ``terminé`` vaut False
        pour une moyenne calculée sur une partie des blocs (point creux).
    title : str, optional
        Titre de la figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = Figure(figsize=(max(6.5, 5.5 * len(panels)), 4.5), layout="constrained")
    axes = fig.subplots(1, len(panels), sharey=True, squeeze=False)[0]
    for ax, (network, curves) in zip(axes, panels.items()):
        for method, points in curves.items():
            points = sorted(points)
            (line,) = ax.plot([p[0] for p in points], [p[1] for p in points], "-", label=method)
            color = line.get_color()
            for eps, ce, complete in points:
                ax.plot(eps, ce, "o", color=color, markersize=5, markerfacecolor=color if complete else "none")
            best = min(points, key=lambda p: p[1])
            ax.plot(best[0], best[1], "*", color=color, markersize=17, markeredgecolor="black", zorder=5, clip_on=False)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_xlabel("ε")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title(network)
    highest = max(p[1] for curves in panels.values() for points in curves.values() for p in points)
    axes[0].set_ylim(0, max(2 * highest, 1e-2))
    axes[0].set_ylabel("cross-entropie de validation\n(moyenne des blocs)")
    fig.suptitle(title or "Choix de ε par validation croisée (étoile : ε retenu)")
    return fig


def cv_curves_figure(curves, title=None):
    """Courbes de validation moyennes sur les blocs, une par combinaison de réglages.

    Parameters
    ----------
    curves : dict
        ``{étiquette: [historique du bloc 0, historique du bloc 1, ...]}``, chaque
        historique étant la liste ``{"step", "err", "ce"}`` renvoyée par ``train_run``.
        La moyenne est prise, à chaque pas, sur les blocs qui ont ce pas ; une
        courbe calculée sur moins de blocs que les autres est tracée en pointillés.
    title : str, optional
        Titre de la figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = Figure(figsize=(11, 4), layout="constrained")
    ax_err, ax_ce = fig.subplots(1, 2)
    n_max = max((len(h) for h in curves.values()), default=0)
    for label, histories in curves.items():
        steps = sorted({p["step"] for h in histories for p in h})
        by_step = {s: [p for h in histories for p in h if p["step"] == s] for s in steps}
        style = "-" if len(histories) == n_max else "--"
        name = label if len(histories) == n_max else f"{label} ({len(histories)} blocs)"
        (line,) = ax_err.plot(steps, [100 * np.mean([p["err"] for p in by_step[s]]) for s in steps],
                              style, label=name)
        ax_ce.plot(steps, [np.mean([p["ce"] for p in by_step[s]]) for s in steps], style,
                   color=line.get_color(), label=name)
    ax_err.set_ylabel("erreur de validation (%, moyenne des blocs)")
    ax_ce.set_ylabel("cross-entropie de validation (moyenne des blocs)")
    ax_ce.set_yscale("log")
    for ax in (ax_err, ax_ce):
        ax.set_xlabel("pas d'entraînement")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title or "Validation croisée : courbes de validation moyennes")
    return fig
