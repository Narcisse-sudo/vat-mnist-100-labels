"""Pertes : virtual adversarial loss (LDS), perturbation aléatoire (RPT), entropie conditionnelle.

VAT (Miyato et al., 2018) en deux étapes, sur des images SANS étiquette :
1. chercher la petite modification r_adv (de norme eps) qui change le plus la
   réponse du réseau (une itération de la méthode de la puissance suffit) ;
2. pénaliser l'écart (divergence KL) entre la réponse sur x et celle sur x + r_adv.
"""

import torch
import torch.nn.functional as F


def _normalize(d):
    """Chaque perturbation ramenée à une norme euclidienne de 1 (une par image)."""
    flat = d.flatten(1)
    return (flat / (flat.norm(dim=1, keepdim=True) + 1e-12)).view_as(d)


def _kl(p, logits_q):
    """KL(p || q) moyenne sur le mini-lot ; p est une probabilité, q donnée par ses logits."""
    return F.kl_div(F.log_softmax(logits_q, dim=1), p, reduction="batchmean")


def vat_loss(model, x, eps, xi=1e-6, n_power=1):
    """Perte VAT (LDS) d'un mini-lot x ; aucun label n'est utilisé.

    eps     : norme de la perturbation adverse (5.0 pour MNIST dans l'article) ;
    xi      : petit pas utilisé pour estimer la direction la plus sensible ;
    n_power : nombre d'itérations de la méthode de la puissance (1 dans l'article).
    """
    with torch.no_grad():
        p = F.softmax(model(x), dim=1)  # réponse actuelle, considérée comme fixe
    d = torch.randn_like(x)
    for _ in range(n_power):
        d = (xi * _normalize(d)).requires_grad_()
        grad = torch.autograd.grad(_kl(p, model(x + d)), d)[0]
        d = grad.detach()
    r_adv = eps * _normalize(d)
    return _kl(p, model(x + r_adv))
