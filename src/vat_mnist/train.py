"""Boucle d'entraînement commune (baseline supervisée et semi-supervisée)."""

import logging
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from vat_mnist.losses import entropy_loss, vat_loss

from torch.utils.tensorboard import SummaryWriter

from vat_mnist import visualize as V
from vat_mnist.data import infinite_batches
from vat_mnist.evaluate import evaluate, predict_proba, snapshot_dir
from vat_mnist.models import build_model

# Graphiques TensorBoard qui superposent entraînement, validation et test
TB_LAYOUT = {
    "Courbes": {
        "Erreur : entraînement, validation, test": ["Multiline", ["erreur/train", "erreur/val", "erreur/test"]],
        "Exactitude : entraînement, validation, test": ["Multiline", ["exactitude/train", "exactitude/val", "exactitude/test"]],
        "Cross-entropie : entraînement, validation, test": ["Multiline", ["ce/train", "ce/val", "ce/test"]],
    }
}

METHODS = ("baseline", "rpt", "vat", "vat_entmin")

logger = logging.getLogger(__name__)

def compute_loss(model, x_l, y_l, x_ul, method, eps=None, alpha=1.0, xi=1e-2, entmin_weight=1.0):
    """Perte totale d'un pas d'entraînement pour une méthode donnée.

    - ``"baseline"`` : cross-entropy sur le lot labellisé ;
    - ``"rpt"`` : cross-entropy + ``alpha`` * LDS avec une direction aléatoire ;
    - ``"vat"`` : cross-entropy + ``alpha`` * LDS avec la direction adverse ;
    - ``"vat_entmin"`` : comme ``"vat"``, plus l'entropie conditionnelle des
      prédictions sur le lot non labellisé.

   

    Parameters
    ----------
    model : torch.nn.Module
        Classifieur renvoyant des logits de forme (B, C), en mode entraînement.
    x_l : torch.Tensor
        Lot d'images labellisées, de forme (B_l, 784).
    y_l : torch.Tensor
        Labels du lot labellisé, de forme (B_l,).
    x_ul : torch.Tensor
        Lot d'images non labellisées, de forme (B_ul, 784). Ignoré par
        ``"baseline"``.
    method : str
        Une des valeurs de ``METHODS``.
    eps : float, optional
        Norme de la perturbation ; obligatoire pour toutes les méthodes sauf
        ``"baseline"``.
    alpha : float, optional
        Poids de la LDS dans la perte totale (défaut : 1).
    xi : float, optional
        Pas des différences finies de l'itération de puissance (défaut : 1e-2).
    entmin_weight : float, optional
        Poids de l'entropie conditionnelle pour ``"vat_entmin"`` (défaut : 1).

    Returns
    -------
    loss : torch.Tensor
        Scalaire à rétropropager.
    logs : dict
        Valeurs (float) de chaque terme calculé : ``"ce"``, et selon la méthode
        ``"lds"`` et ``"ent"``.

    Raises
    ------
    ValueError
        Si ``method`` est inconnue, ou si ``eps`` manque pour une méthode
        semi-supervisée.
    """
  
    if method not in METHODS:
        raise ValueError(f"méthode inconnue : {method!r} (attendu : {METHODS})")
    if method != "baseline" and eps is None:
        raise ValueError(f"eps est obligatoire pour la méthode {method!r}")

    ce = F.cross_entropy(model(x_l), y_l)
    loss = ce
    logs = {"ce": ce.item()}

    if method != "baseline":
        n_power = 0 if method == "rpt" else 1
        lds = vat_loss(model, x_ul, eps, xi=xi, n_power=n_power)
        loss = loss + alpha * lds
        logs["lds"] = lds.item()

    if method == "vat_entmin":
        ent = entropy_loss(model(x_ul))
        loss = loss + entmin_weight * ent
        logs["ent"] = ent.item()

    return loss, logs


def make_optimizer(model, lr, n_updates, decay_start, schedule="linear", lr_decay=0.9, decay_every=500):
    """Crée l'optimiseur Adam et le calendrier du learning rate.

    Deux calendriers :

    - ``"linear"`` : ``lr`` constant jusqu'au pas ``decay_start``, puis décroissance
      linéaire jusqu'à 0 au pas ``n_updates`` ;
    - ``"step"`` : ``lr`` multiplié par ``lr_decay`` tous les ``decay_every`` pas
      (0,9 tous les 500 pas : ``lr`` divisé par environ 8 au pas 10 000) ;
      ``decay_start`` n'est alors pas utilisé.

 
    Parameters
    ----------
    model : torch.nn.Module
        Modèle dont les paramètres sont optimisés.
    lr : float
        Learning rate initial.
    n_updates : int
        Nombre total de pas d'entraînement.
    decay_start : int
        Pas à partir duquel le learning rate commence à décroître.

    Returns
    -------
    optimizer : torch.optim.Adam
        Optimiseur à appeler à chaque pas (``optimizer.step()``).
    scheduler : torch.optim.lr_scheduler.LambdaLR
        Calendrier à faire avancer après chaque pas (``scheduler.step()``).

    Raises
    ------
    ValueError
        Si ``decay_start`` n'est pas compris entre 0 et ``n_updates - 1``.
    """

    if schedule not in ("linear", "step"):
        raise ValueError(f"schedule={schedule!r} : attendu 'linear' ou 'step'")
    if schedule == "linear" and not 0 <= decay_start < n_updates:
        raise ValueError(
            f"decay_start={decay_start} doit être compris entre 0 et n_updates - 1 = {n_updates - 1}"
        )
    if schedule == "step" and not (0 < lr_decay <= 1 and decay_every > 0):
        raise ValueError(f"lr_decay={lr_decay} doit être dans ]0, 1] et decay_every={decay_every} > 0")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    def factor(step):
        if schedule == "step":
            return lr_decay ** (step // decay_every)
        if step < decay_start:
            return 1.0
        return max(0.0, (n_updates - step) / (n_updates - decay_start))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)

    return optimizer, scheduler


def save_checkpoint(path, state):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def rampup_factor(step, rampup):
    """Facteur de montée progressive du poids de la LDS, entre 0 et 1.

    Courbe exp(-5 (1 - t)^2), avec t = step / rampup : le poids part d'environ
    0,007, atteint 1 au pas ``rampup``, puis y reste. Avec ``rampup <= 0``, le
    facteur vaut toujours 1.

    Sans montée, le réseau, dont les sorties sont presque uniformes au départ,
    peut rester plat sur les images non labellisées (LDS nulle) et apprendre les
    labels par cœur : toutes les prédictions tombent dans une seule classe.
    """
    if rampup <= 0:
        return 1.0
    t = min(step, rampup) / rampup
    return math.exp(-5.0 * (1.0 - t) ** 2)


def train_run(
    data,
    method,
    seed,
    eps=None,
    alpha=1.0,
    alpha_rampup=0,
    xi=1e-2,
    entmin_weight=1.0,
    lr=0.002,
    n_updates=50_000,
    decay_start=None,
    lr_schedule="linear",
    lr_decay=0.9,
    decay_every=500,
    batch_size_l=64,
    batch_size_ul=256,
    model_name="mlp",
    layer_sizes=(784, 1200, 600, 300, 150, 10),
    noise_std=0.5,
    dropout=0.0,
    log_every=100,
    eval_every=1000,
    log_dir=None,
    device="cpu",
    checkpoint_path=None,
    checkpoint_every=5000,
    snapshot_every=None,
    image_every=None,
    n_images=16,
):
    """Entraîne un réseau (``model_name``, voir ``models.build_model``) avec une méthode.

    ``lr_schedule``, ``lr_decay``, ``decay_every`` : calendrier du learning rate
    (voir ``make_optimizer``).
    ``alpha_rampup`` : nombre de pas de la montée progressive du poids de la LDS
    (0 : poids ``alpha`` dès le départ, voir ``rampup_factor``).
    """

    torch.manual_seed(seed)
    layer_sizes = list(layer_sizes)
    model = build_model(model_name, layer_sizes=layer_sizes, noise_std=noise_std, dropout=dropout).to(device)
    model.train()


    x_l = data["x_l"].to(device)
    y_l = data["y_l"].to(device)
    x_ul = data["x_ul"].to(device)
    has_val = "x_val" in data
    if has_val:
        x_val = data["x_val"].to(device)
        y_val = data["y_val"].to(device)
    l_batches = infinite_batches(x_l, y_l, batch_size=batch_size_l, seed=seed)
    ul_batches = infinite_batches(x_ul, batch_size=batch_size_ul, seed=seed + 1)
    logger.info(
        "Entraînement %s | eps=%s | graine %d | %d pas | %s | %d labels, %d non labellisées%s",
        method, eps, seed, n_updates, device, len(x_l), len(x_ul),
        f", {len(x_val)} de validation" if has_val else "",
    )

   
    if decay_start is None:
        decay_start = n_updates // 2
    optimizer, scheduler = make_optimizer(model, lr, n_updates, decay_start, schedule=lr_schedule,
                                          lr_decay=lr_decay, decay_every=decay_every)

  
    config = {
        "method": method, "seed": seed, "eps": eps, "alpha": alpha, "alpha_rampup": alpha_rampup, "xi": xi,
        "entmin_weight": entmin_weight, "lr": lr, "n_updates": n_updates,
        "decay_start": decay_start, "lr_schedule": lr_schedule, "lr_decay": lr_decay,
        "decay_every": decay_every, "batch_size_l": batch_size_l,
        "batch_size_ul": batch_size_ul, "model_name": model_name, "layer_sizes": layer_sizes,
        "noise_std": noise_std, "dropout": dropout,
    }

    # Reprise depuis un point de reprise existant, sinon départ au pas 0.
    start, history, sums, train_curve = 0, [], {}, []
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        # Les points de reprise antérieurs au choix du modèle sont des MLP.
        if {"model_name": "mlp", **ckpt["config"]} != config:
            raise ValueError(
                f"{checkpoint_path} vient d'un autre entraînement : "
                f"{ckpt['config']} au lieu de {config}"
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start, history, sums = ckpt["step"], ckpt["history"], ckpt["sums"]
        train_curve = ckpt.get("train_curve", [])
        torch.set_rng_state(ckpt["rng_cpu"].cpu())  
        if ckpt["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_cuda"]])
 
        for _ in range(start):
            next(l_batches)
            next(ul_batches)
        if start == n_updates:
            logger.info("Déjà terminé : modèle relu depuis %s", checkpoint_path)
        else:
            logger.info("Reprise de %s au pas %d/%d", checkpoint_path, start, n_updates)

    # TensorBoard : efface les points écrits après le dernier point de reprise.
    writer = None
    if log_dir is not None:
        writer = SummaryWriter(log_dir, purge_step=start + 1) if start > 0 else SummaryWriter(log_dir)
        writer.add_custom_scalars(TB_LAYOUT)

    # Images suivies dans TensorBoard : toujours les mêmes, pour voir leur évolution.
    if has_val:
        img_x, img_y = x_val[:n_images], y_val[:n_images].cpu()
        img_tag, img_title = "images/predictions_validation", "bloc de validation"
    else:
        img_x, img_y = x_ul[:n_images], None
        img_tag, img_title = "images/predictions_non_labellisees", "images non labellisées"

    # Instantanés pour la courbe de test (calculée après l'entraînement).
    snapshots = None
    if snapshot_every is not None and checkpoint_path is not None:
        snapshots = snapshot_dir(checkpoint_path)
        snapshots.mkdir(parents=True, exist_ok=True)

    t_start = t_last = time.time()
    last_avgs = {}  # moyennes des pertes sur les log_every derniers pas
    for step in range(start + 1, n_updates + 1):
        xb_l, yb_l = next(l_batches)
        (xb_ul,) = next(ul_batches)  

        alpha_t = alpha * rampup_factor(step, alpha_rampup)
        loss, logs = compute_loss(model, xb_l, yb_l, xb_ul, method, eps=eps, alpha=alpha_t, xi=xi,
                                  entmin_weight=entmin_weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Moyennes des pertes et learning rate, tous les log_every pas.
        for k, v in logs.items():
            sums[k] = sums.get(k, 0.0) + v
        if step % log_every == 0:
            last_avgs = {k: total / log_every for k, total in sums.items()}
            current_lr = optimizer.param_groups[0]["lr"]
            if writer is not None:
                for k, avg in last_avgs.items():
                    writer.add_scalar(f"perte/{k}", avg, step)
                writer.add_scalar("optim/lr", current_lr, step)
                if method != "baseline":
                    writer.add_scalar("optim/alpha", alpha_t, step)
            logger.debug("pas %d | %s | lr %.5f", step,
                         " | ".join(f"{k} {v:.4f}" for k, v in last_avgs.items()), current_lr)
            sums = {}

        # Évaluations : images labellisées d'entraînement, puis bloc de validation.
        metrics = None
        if step % eval_every == 0 or step == n_updates:
            train_metrics = evaluate(model, x_l, y_l)
            point = {"step": step, "lr": optimizer.param_groups[0]["lr"],
                     "train_ce": train_metrics["ce"], "train_err": train_metrics["err"],
                     **{f"loss_{k}": v for k, v in last_avgs.items()}}
            if has_val:
                metrics = evaluate(model, x_val, y_val)
                history.append({"step": step, **metrics})
                point.update(val_ce=metrics["ce"], val_err=metrics["err"])
            train_curve.append(point)
            if writer is not None:
                for split, m in [("train", train_metrics), ("val", metrics)]:
                    if m is not None:
                        writer.add_scalar(f"erreur/{split}", m["err"], step)
                        writer.add_scalar(f"exactitude/{split}", 1 - m["err"], step)
                        writer.add_scalar(f"ce/{split}", m["ce"], step)

        # Images dans TensorBoard : prédictions et perturbations (générateur à
        # part : la suite aléatoire de l'entraînement n'est pas modifiée).
        if writer is not None and image_every is not None and (step % image_every == 0 or step == n_updates):
            writer.add_figure(img_tag, V.prediction_grid(
                img_x, predict_proba(model, img_x), img_y, title=f"{img_title}, pas {step}"), step)
            if method != "baseline":
                writer.add_figure("images/perturbations", V.perturbation_figure(
                    model, img_x[:4], eps, xi, n_power=0 if method == "rpt" else 1,
                    labels=img_y[:4] if img_y is not None else None,
                    title=f"{method}, eps = {eps}, pas {step}"), step)

        # Progression dans la console, tous les eval_every pas et au dernier pas.
        if step % eval_every == 0 or step == n_updates:
            now = time.time()
            n_steps = step % eval_every or eval_every  # pas faits depuis la dernière ligne
            line = f"pas {step:>{len(str(n_updates))}}/{n_updates}"
            line += "".join(f" | {k} {v:.4f}" for k, v in last_avgs.items())
            line += f" | lr {optimizer.param_groups[0]['lr']:.5f}"
            if metrics is not None:
                line += f" | val ce {metrics['ce']:.4f} err {metrics['err']:.2f}"
            line += f" | {(now - t_last) / min(n_steps, step - start):.3f} s/pas"
            logger.info(line)
            t_last = now

        # Instantané (poids seulement) pour la courbe de test.
        if snapshots is not None and (step % snapshot_every == 0 or step == n_updates):
            save_checkpoint(snapshots / f"step_{step:07d}.pt", {"step": step, "model": model.state_dict()})

        # Point de reprise tous les checkpoint_every pas et au dernier pas.
        if checkpoint_path is not None and (step % checkpoint_every == 0 or step == n_updates):
            save_checkpoint(checkpoint_path, {
                "config": config,
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "train_curve": train_curve,
                "sums": sums,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            })
            logger.info("Point de reprise enregistré au pas %d : %s", step, checkpoint_path)

    if writer is not None:
        writer.close()
    if start < n_updates:
        elapsed = time.time() - t_start
        logger.info("Fin de l'entraînement en %d min %d s", elapsed // 60, elapsed % 60)
    return model, history