"""Pertes : virtual adversarial loss (LDS), perturbation aléatoire (RPT), entropie conditionnelle."""

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


#--------------------------------------------------------------
# Fonctions utilitaires
#--------------------------------------------------------------
def _l2_normalize(d):
    """Normalise chaque élément d'un lot à une norme L2 de 1.

    Parameters
    ----------
    d : torch.Tensor
        Tenseur de forme (B, ...) : B directions, une par image.

    Returns
    -------
    torch.Tensor
        Tenseur de même forme que ``d``, dont chaque élément ``d[i]`` a une
        norme L2 égale à 1.

    Example
    -------
    >>> d = torch.tensor([[3., 4.], [1., 2.]])
    >>> _l2_normalize(d)
    tensor([[0.6000, 0.8000],
            [0.4472, 0.8944]])
    """
    norm = d.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (d.flatten(1) / norm).view_as(d)



def kl_logits(p_logit, q_logit):
    """Divergence de Kullback-Leibler KL[p ‖ q] moyennée sur le lot.

    Parameters
    ----------
    p_logit : torch.Tensor
        Logits de la distribution de référence p, de forme (B, C).
    q_logit : torch.Tensor
        Logits de la distribution à évaluer q, de forme (B, C).

    Returns
    -------
    torch.Tensor
        Scalaire : moyenne sur le lot.
    """
    log_p = F.log_softmax(p_logit, dim=1)
    log_q = F.log_softmax(q_logit, dim=1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=1).mean()


@contextmanager
def frozen_bn_stats(model):
    """Empêche les passes avant de modifier les statistiques des BatchNorm.

    Dans le bloc, les couches BatchNorm normalisent toujours avec les
    statistiques du mini-lot, mais leurs moyennes glissantes (``running_mean``
    et ``running_var``), utilisées à l'évaluation, ne sont pas mises à jour.

    Parameters
    ----------
    model : torch.nn.Module
        Le modèle dont les couches BatchNorm doivent être gelées.

    Example
    -------
    >>> with frozen_bn_stats(model):  # doctest: +SKIP
    ...     logits = model(x)  # running_mean et running_var ne sont pas mis à jour
    """

    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, momentum in zip(bns, saved):
            m.momentum = momentum


def _forward(model, x, seed):
    """Passe avant avec un tirage aléatoire interne fixé.

    Le bruit gaussien et le dropout du modèle sont tirés avec ``seed`` : deux
    appels avec la même graine appliquent le même bruit. L'état du générateur
    aléatoire global est restauré à la sortie.

    Parameters
    ----------
    model : torch.nn.Module
        Le modèle à évaluer.
    x : torch.Tensor
        Entrée du modèle.
    seed : int
        La graine du générateur de nombres aléatoires pour le bruit.

    Returns
    -------
    torch.Tensor
        Logits du modèle, de forme (B, C).
    """

    device = [x.device] if x.is_cuda else []
    with torch.random.fork_rng(devices=device):
        torch.manual_seed(seed)
        return model(x)


#--------------------------------------------------------------
# Pertes
# -------------------------------------------------------------

def vat_loss(model, x, eps, xi=1e-2, n_power=1):
    """LDS : divergence entre la prédiction sur x et sur x + r_vadv.

    La perturbation r_vadv, de norme L2 ``eps`` pour chaque image, approche la
    direction qui modifie le plus la prédiction du modèle autour de x. Elle est
    obtenue par itération de puissance avec différences finies.

    Parameters
    ----------
    model : torch.nn.Module
        Classifieur renvoyant des logits de forme (B, C).
    x : torch.Tensor
        Lot d'images non labellisées, de forme (B, ...).
    eps : float
        Norme L2 de la perturbation adverse (à choisir par validation croisée).
    xi : float, optional
        Pas des différences finies pour trouver la direction (défaut : 1e-2).
        Une valeur trop petite (par ex. 1e-6) atteint la limite de précision du
        float32 et dégrade la direction obtenue.
    n_power : int, optional
        Nombre d'itérations de puissance (défaut : 1). Avec 0, la direction
        reste aléatoire : on obtient la perte RPT.

    Returns
    -------
    torch.Tensor
        Scalaire : LDS moyenne sur le lot.
    """

    seed = int(torch.randint(2**31 - 1, (1,)))
    with torch.no_grad():
        p_logit = _forward(model, x, seed)

    d = _l2_normalize(torch.randn_like(x))

    with frozen_bn_stats(model):
        for _ in range(n_power):
            d.requires_grad_(True)
            q_logit = _forward(model, x + xi * d, seed)
            kl = kl_logits(p_logit, q_logit)
            grad = torch.autograd.grad(kl, d)[0]
            d = _l2_normalize(grad)

        r_vadv = eps * d.detach()

        q_logit = _forward(model, x + r_vadv, seed)
        return kl_logits(p_logit, q_logit)


def entropy_loss(logit):
    """Entropie conditionnelle moyenne des prédictions.

    Parameters
    ----------
    logit : torch.Tensor
        Logits du modèle, de forme (B, C).

    Returns
    -------
    torch.Tensor
        Scalaire : entropie moyenne sur le lot.
    """
    log_p = F.log_softmax(logit, dim=1)
    return -(log_p.exp() * log_p).sum(dim=1).mean()
