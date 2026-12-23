"""Boucle d'entraînement commune (baseline supervisée et semi-supervisée)."""

import hashlib
import logging
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.tensorboard import SummaryWriter

from vat_mnist import visualize as V
from vat_mnist.data import infinite_batches
from vat_mnist.evaluate import evaluate, predict_proba
from vat_mnist.losses import entropy_loss, frozen_bn_stats, vat_loss
from vat_mnist.models import build_model, flat_input
from vat_mnist.statut import RunStatus

# Graphiques TensorBoard qui superposent entraînement et validation
TB_LAYOUT = {
    "Courbes": {
        "Erreur : entraînement et validation": ["Multiline", ["erreur/train", "erreur/val"]],
        "Exactitude : entraînement et validation": ["Multiline", ["exactitude/train", "exactitude/val"]],
        "Cross-entropie : entraînement et validation": ["Multiline", ["ce/train", "ce/val"]],
    }
}

METHODS = ("baseline", "rpt", "vat", "vat_entmin")

# Réseau par défaut de train_run : le MLP de l'article.
DEFAULT_MODEL = {"name": "mlp", "layer_sizes": [784, 1200, 600, 300, 150, 10], "noise_std": 0.5, "dropout": 0.0}

logger = logging.getLogger(__name__)

# Images non labellisées dont on suit les chiffres prédits pendant l'entraînement.
MONITOR_IMAGES = 2000


def compute_loss(model, x_l, y_l, x_ul, method, eps=None, alpha=1.0, xi=1e-2, entmin_weight=1.0,
                 n_power=1):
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
        Lot d'images labellisées : (B_l, 784) pour le MLP, (B_l, 1, 28, 28) pour le CNN.
    y_l : torch.Tensor
        Labels du lot labellisé, de forme (B_l,).
    x_ul : torch.Tensor
        Lot d'images non labellisées, de même format que ``x_l``. Ignoré par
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
    n_power : int, optional
        Itérations de puissance de VAT (défaut : 1) ; ``"rpt"`` n'en fait aucune.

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
        iterations = 0 if method == "rpt" else n_power
        lds = vat_loss(model, x_ul, eps, xi=xi, n_power=iterations)
        loss = loss + alpha * lds
        logs["lds"] = lds.item()

    if method == "vat_entmin":
        ent = entropy_loss(model(x_ul))
        loss = loss + entmin_weight * ent
        logs["ent"] = ent.item()

    return loss, logs


DEFORMATIONS = ("rotation", "zoom", "inclinaison", "decalage")


def random_deformation(x, rotation=0.0, zoom=0.0, inclinaison=0.0, decalage=0.0):
    """Déforme légèrement chaque image, avec un tirage uniforme par image.

    Parameters
    ----------
    x : torch.Tensor
        Images de 28 x 28 pixels, de forme (B, 784) ou (B, 1, 28, 28), fond à 0.
    rotation : float, optional
        Angle maximal, en degrés, dans les deux sens.
    zoom : float, optional
        Écart maximal de l'échelle autour de 1 (0.1 : de 0,9 à 1,1).
    inclinaison : float, optional
        Cisaillement horizontal maximal, dans les deux sens.
    decalage : float, optional
        Décalage maximal, en pixels, en hauteur et en largeur.

    Returns
    -------
    torch.Tensor
        Images déformées, de même forme que ``x``.
    """
    n = len(x)

    def draw(bound):
        return (2 * torch.rand(n, device=x.device) - 1) * bound

    angle, scale, shear = draw(math.radians(rotation)), 1 + draw(zoom), draw(inclinaison)
    dx, dy = draw(decalage / 14), draw(decalage / 14)  # l'image va de -1 à 1 : 14 pixels par unité
    matrix = torch.stack([
        torch.stack([scale * angle.cos(), shear - scale * angle.sin(), dx], dim=1),
        torch.stack([scale * angle.sin(), scale * angle.cos(), dy], dim=1),
    ], dim=1)
    images = x.reshape(n, 1, 28, 28)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False).reshape(x.shape)


SCHEDULES = ("linear", "step", "random", "cosine", "sqrt")
OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "radam": torch.optim.RAdam}
ADAMW_WEIGHT_DECAY = 0.01


class _NoSchedule:
    """Pour le pas aléatoire : le learning rate est réglé pas à pas par ``backtracking_step``."""

    def step(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass


def warmup_factor(update, warmup):
    """Montée linéaire : fraction du learning rate au pas ``update`` (1 après ``warmup`` pas)."""
    return min(1.0, update / warmup) if warmup else 1.0


def make_optimizer(model, lr, n_updates, decay_start, schedule="linear", lr_decay=0.9, decay_every=500,
                   optimizer="adam", warmup=0, epoch=1):
    """Crée l'optimiseur et le calendrier du learning rate.

    Optimiseurs : ``"adam"``, ``"adamw"`` (décroissance des poids 0,01) et ``"radam"``.

    Calendriers :

    - ``"linear"`` : ``lr`` constant jusqu'au pas ``decay_start``, puis décroissance
      linéaire jusqu'à 0 au pas ``n_updates`` ;
    - ``"step"`` : ``lr`` multiplié par ``lr_decay`` tous les ``decay_every`` pas
      (``decay_start`` n'est alors pas utilisé) ;
    - ``"random"`` : pas aléatoire, voir ``backtracking_step`` ; le calendrier
      renvoyé ne fait rien ;
    - ``"cosine"`` : ``lr / 2 * (1 + cos(pi * t / n_updates))``, de ``lr`` à 0 ;
    - ``"sqrt"`` : ``lr / sqrt(t)`` avec ``t`` en époques de ``epoch`` pas, le learning
      rate restant ``lr`` pendant la première.

    ``warmup`` : montée linéaire sur ce nombre de pas (0 : aucune), multipliée par le
    calendrier. Avec le pas aléatoire, elle porte sur le plafond du learning rate :
    l'optimiseur part de ``lr / warmup``.

    Returns
    -------
    optimizer : torch.optim.Optimizer
        Optimiseur à appeler à chaque pas.
    scheduler
        Calendrier à faire avancer après chaque pas (``scheduler.step()``).

    Raises
    ------
    ValueError
        Si un réglage est inconnu ou incohérent.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule={schedule!r} : attendu une valeur de {SCHEDULES}")
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer={optimizer!r} : attendu une valeur de {tuple(OPTIMIZERS)}")
    if schedule == "linear" and not 0 <= decay_start < n_updates:
        raise ValueError(
            f"decay_start={decay_start} doit être compris entre 0 et n_updates - 1 = {n_updates - 1}"
        )
    if schedule == "step" and not (0 < lr_decay <= 1 and decay_every > 0):
        raise ValueError(f"lr_decay={lr_decay} doit être dans ]0, 1] et decay_every={decay_every} > 0")

    if warmup < 0 or epoch < 1:
        raise ValueError(f"warmup={warmup} doit être positif ou nul et epoch={epoch} au moins 1")

    options = {"weight_decay": ADAMW_WEIGHT_DECAY} if optimizer == "adamw" else {}
    first = lr * warmup_factor(1, warmup) if schedule == "random" else lr
    built = OPTIMIZERS[optimizer](model.parameters(), lr=first, **options)
    if schedule == "random":
        return built, _NoSchedule()

    def decay(step):
        if schedule == "step":
            return lr_decay ** (step // decay_every)
        if schedule == "cosine":
            return 0.5 * (1 + math.cos(math.pi * min(step, n_updates) / n_updates))
        if schedule == "sqrt":
            return 1 / math.sqrt(max(1.0, step / epoch))
        if step < decay_start:
            return 1.0
        return max(0.0, (n_updates - step) / (n_updates - decay_start))

    def factor(step):  # facteur du pas de rang step + 1
        return decay(step) * warmup_factor(step + 1, warmup)

    return built, torch.optim.lr_scheduler.LambdaLR(built, lr_lambda=factor)


def backtracking_step(optimizer, loss_at, lr_max, lr_min=1e-6, growth=1.1, shrink=(0.1, 0.9), tries=5):
    """Applique un pas avec recherche linéaire par rebroussement à facteur aléatoire.

    Les gradients doivent être calculés. ``loss_at(graine)`` renvoie la perte totale
    du lot courant, avec un aléa fixé par la graine : elle est comparée avant et après
    le pas, sur le seul lot d'apprentissage. Tant que la perte ne baisse pas, le pas
    est multiplié par un facteur tiré uniformément dans ``shrink`` (au plus ``tries``
    fois, sans descendre sous ``lr_min``). Les mises à jour d'Adam, AdamW et RAdam
    sont proportionnelles au learning rate : le pas réduit s'obtient en raccourcissant
    le déplacement, sans refaire le calcul de l'optimiseur.

    Après un succès, le learning rate suivant est le pas accepté multiplié par
    ``growth``, plafonné à ``lr_max``. Après un échec, les poids sont inchangés.

    Returns
    -------
    reductions : int
        Nombre de réductions du pas.
    accepted : bool
        True si la perte a baissé.
    """
    params = [p for group in optimizer.param_groups for p in group["params"]]
    seed = int(torch.randint(2**31 - 1, (1,)))
    before = loss_at(seed)
    old = [p.detach().clone() for p in params]
    lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    moves = [p.detach() - o for p, o in zip(params, old)]

    def set_lr(value):
        for group in optimizer.param_groups:
            group["lr"] = value

    factor = 1.0
    for reductions in range(tries + 1):
        if loss_at(seed) < before:
            set_lr(min(lr * factor * growth, lr_max))
            return reductions, True
        if reductions == tries:
            break
        draw = shrink[0] + (shrink[1] - shrink[0]) * torch.rand(1).item()
        factor = max(factor * draw, min(1.0, lr_min / lr))
        with torch.no_grad():
            for p, o, move in zip(params, old, moves):
                p.copy_(o + factor * move)
    with torch.no_grad():
        for p, o in zip(params, old):
            p.copy_(o)
    set_lr(max(lr * factor, lr_min))
    return tries, False


def save_checkpoint(path, state):
    """Écrit le point de reprise ``state`` de façon atomique (fichier temporaire puis renommage)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def save_network(checkpoint_path, network_path):
    """Garde le réseau final d'un entraînement terminé, sans l'état de reprise.

    Le fichier contient les poids (``model``), tous les réglages et l'empreinte des
    données (``config``), le nombre de pas (``step``) et la courbe de validation
    (``history``). Le réseau se relit avec ``build_model(**config["model"])``.

    Parameters
    ----------
    checkpoint_path : pathlib.Path
        Point de reprise écrit au dernier pas par ``train_run``.
    network_path : pathlib.Path
        Fichier à écrire.

    Returns
    -------
    pathlib.Path
        Le fichier écrit.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if ckpt["step"] != ckpt["config"]["n_updates"]:
        raise ValueError(f"{checkpoint_path} : entraînement arrêté au pas {ckpt['step']} "
                         f"sur {ckpt['config']['n_updates']}")
    network_path = Path(network_path)
    network_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = network_path.with_name(network_path.name + ".tmp")
    torch.save({key: ckpt[key] for key in ("model", "config", "step", "history")}, tmp)
    os.replace(tmp, network_path)
    return network_path


def predicted_shares(model, x):
    """Part de chacun des 10 chiffres dans les prédictions sur ``x`` (aucun label utilisé).

    Surveillance d'un repli sur quelques chiffres : les images sont équilibrées, un
    réseau sain en prédit environ 10 % chacun. En début d'entraînement, les
    statistiques de BatchNorm en retard peuvent déséquilibrer ces parts. Le calcul
    se fait en mode évaluation : ni les poids, ni la suite aléatoire ne changent.
    """
    predictions = predict_proba(model, x).argmax(1)
    return (torch.bincount(predictions, minlength=10).float() / len(x)).tolist()


def data_fingerprint(data):
    """Empreinte des indices utilisés (labels, non labellisés, validation) ; None s'ils sont absents."""
    if "idx_l" not in data:
        return None
    digest = hashlib.md5()
    for key in ("idx_l", "idx_ul", "idx_val"):
        digest.update(key.encode("utf-8"))
        if key in data:
            digest.update(data[key].cpu().numpy().tobytes())
    return digest.hexdigest()


def train_run(*args, status_dir=None, run_name=None, stage=None, **kwargs):
    """Entraîne un réseau (voir ``_train_run``) et écrit son statut en direct.

    ``status_dir`` : dossier des statuts (``<paths.results>/statut``) ; ``run_name`` :
    nom de cet entraînement ; ``stage`` : ``"recherche"``, ``"imbriquée"`` ou
    ``"final"``. Sans ``status_dir`` ni ``run_name``, rien n'est écrit. Le statut
    passe à « en cours » au départ, suit le pas et la validation, puis « fini »,
    « échec » (erreur) ou « arrêté » (Ctrl+C).
    """
    status = RunStatus(status_dir, run_name, etape=stage)
    try:
        return _train_run(*args, status=status, **kwargs)
    except KeyboardInterrupt:
        status.update(etat="arrêté")
        raise
    except Exception as exc:
        status.update(etat="échec", erreur=f"{type(exc).__name__}: {exc}"[:300])
        raise


def _train_run(
    data,
    method,
    seed,
    eps=None,
    alpha=1.0,
    xi=1e-2,
    entmin_weight=1.0,
    n_power=1,
    lr=0.002,
    n_updates=50_000,
    decay_start=None,
    lr_schedule="linear",
    lr_decay=0.9,
    decay_every=500,
    optimizer="adam",
    warmup_epochs=0,
    batch_size_l=64,
    batch_size_ul=256,
    model_config=None,
    log_every=100,
    eval_every=1000,
    log_dir=None,
    device="cpu",
    checkpoint_path=None,
    checkpoint_every=5000,
    image_every=None,
    n_images=16,
    deformations=None,
    status=None,
):
    """Entraîne un réseau avec une méthode.

    ``model_config`` : la section ``model`` de la config, passée entière à
    ``models.build_model`` (``{"name": "mlp", "layer_sizes": ..., ...}``) ; défaut :
    ``DEFAULT_MODEL``. Elle est enregistrée dans le point de reprise, qui suffit
    ensuite à recréer le réseau, quel qu'il soit (MLP, CNN...).

    ``optimizer``, ``lr_schedule``, ``lr_decay``, ``decay_every`` : optimiseur et
    calendrier du learning rate (voir ``make_optimizer`` et ``backtracking_step``).
    ``warmup_epochs`` : montée progressive sur ce nombre d'époques ; une époque est un
    passage sur les images non labellisées (``len(x_ul) // batch_size_ul`` pas).

    ``deformations`` : amplitudes de ``random_deformation``, appliquée au lot labellisé à
    chaque pas (baseline seulement) ; None : images d'origine.
    """

    model_config = dict(DEFAULT_MODEL if model_config is None else model_config)
    flat = flat_input(model_config.get("name", "mlp"))
    for key in ("x_l", "x_ul", "x_val"):
        if key in data and data[key].ndim != (2 if flat else 4):
            raise ValueError(
                f"{key} de forme {tuple(data[key].shape)} incompatible avec le réseau "
                f"{model_config.get('name', 'mlp')!r} : charger les données avec flatten={flat}"
            )
    if deformations and method != "baseline":
        raise ValueError(f"deformations n'est prévu que pour la baseline, pas pour {method!r}")
    torch.manual_seed(seed)
    if "layer_sizes" in model_config:
        model_config["layer_sizes"] = list(model_config["layer_sizes"])
    model = build_model(**model_config).to(device)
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
    optimizer_name = optimizer
    epoch = max(1, len(x_ul) // batch_size_ul)
    warmup = warmup_epochs * epoch
    optimizer, scheduler = make_optimizer(model, lr, n_updates, decay_start, schedule=lr_schedule,
                                          lr_decay=lr_decay, decay_every=decay_every, optimizer=optimizer_name,
                                          warmup=warmup, epoch=epoch)
    rng_devices = [] if torch.device(device).type == "cpu" else [torch.cuda.current_device()]

    config = {
        "method": method, "seed": seed, "eps": eps, "alpha": alpha, "xi": xi,
        "entmin_weight": entmin_weight, "lr": lr, "n_updates": n_updates,
        "decay_start": decay_start, "lr_schedule": lr_schedule, "lr_decay": lr_decay,
        "decay_every": decay_every, "batch_size_l": batch_size_l,
        "batch_size_ul": batch_size_ul, "model": model_config,
        "n_power": n_power, "donnees": data_fingerprint(data), "optimizer": optimizer_name,
        "warmup_epochs": warmup_epochs,
    }
    if deformations:  # absent sinon : les anciens points de reprise restent valables
        config["deformations"] = dict(deformations)

    # Reprise depuis un point de reprise existant, sinon départ au pas 0.
    start, history, sums, train_curve = 0, [], {}, []
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if ckpt["config"] != config:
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
        # Les mini-lots déjà vus sont rejoués : la suite est celle d'un entraînement sans coupure.
        for _ in range(start):
            next(l_batches)
            next(ul_batches)
        if start == n_updates:
            logger.info("Déjà terminé : modèle relu depuis %s", checkpoint_path)
        else:
            logger.info("Reprise de %s au pas %d/%d", checkpoint_path, start, n_updates)

    status = status or RunStatus()
    status.update(etat="fini" if start == n_updates else "en cours", methode=method, eps=eps,
                  graine=seed, pas=start, n_pas=n_updates, debut=time.strftime("%Y-%m-%d %H:%M"))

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

    t_start = t_last = time.time()
    last_avgs = {}  # moyennes des pertes sur les log_every derniers pas
    for step in range(start + 1, n_updates + 1):
        xb_l, yb_l = next(l_batches)
        (xb_ul,) = next(ul_batches)
        if deformations:
            xb_l = random_deformation(xb_l, **deformations)

        loss, logs = compute_loss(model, xb_l, yb_l, xb_ul, method, eps=eps, alpha=alpha, xi=xi,
                                  entmin_weight=entmin_weight, n_power=n_power)
        optimizer.zero_grad()
        loss.backward()
        if lr_schedule == "random":
            def loss_at(draw_seed):
                with torch.random.fork_rng(devices=rng_devices), frozen_bn_stats(model):
                    torch.manual_seed(draw_seed)
                    value, _ = compute_loss(model, xb_l, yb_l, xb_ul, method, eps=eps, alpha=alpha, xi=xi,
                                            entmin_weight=entmin_weight, n_power=n_power)
                return value.item()

            reductions, accepted = backtracking_step(optimizer, loss_at,
                                                     lr_max=lr * warmup_factor(step, warmup))
            logs.update(reductions=float(reductions), pas_refuses=float(not accepted))
        else:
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
            shares = predicted_shares(model, x_ul[:MONITOR_IMAGES])
            point.update(pred_part_max=max(shares), pred_absents=sum(s < 0.02 for s in shares))
            logger.info("Chiffres prédits sur les images sans label : part maximale %.0f %%, "
                        "%d chiffre(s) sous 2 %%", 100 * point["pred_part_max"], point["pred_absents"])
            if has_val:
                metrics = evaluate(model, x_val, y_val)
                history.append({"step": step, **metrics})
                point.update(val_ce=metrics["ce"], val_err=metrics["err"])
            train_curve.append(point)
            status.update(pas=step, val_ce=None if metrics is None else metrics["ce"],
                          val_err=None if metrics is None else metrics["err"])
            if writer is not None:
                writer.add_scalar("chiffres_predits/part_max", point["pred_part_max"], step)
                writer.add_scalar("chiffres_predits/sous_2_pourcent", point["pred_absents"], step)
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
                    model, img_x[:4], eps, xi, n_power=0 if method == "rpt" else n_power,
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
        status.update(etat="fini", pas=n_updates, duree_min=round(elapsed / 60, 1))
    return model, history
