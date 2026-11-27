"""Boucle d'entraînement commune (baseline supervisée et semi-supervisée).

À chaque itération : un mini-lot d'images étiquetées (perte d'entropie croisée)
et, si la config a une section `vat`, un mini-lot d'images non étiquetées
(perte VAT, pondérée par alpha). Sans section `vat`, c'est la baseline : seules
les images étiquetées servent.

Pas d'apprentissage comme dans l'article : Adam, multiplié par lr_decay toutes
les decay_every itérations.
"""

import time

import torch
import torch.nn.functional as F

from vat_mnist.data import infinite_batches
from vat_mnist.evaluate import accuracy
from vat_mnist.losses import vat_loss
from vat_mnist.models import build_model
from vat_mnist.utils import set_seed


def train(config, data, seed, device="cpu", iterations=None, log=print):
    """Entraîne un réseau neuf et le renvoie avec l'historique des mesures.

    config     : contenu d'un fichier de configs/ (sections data, model, train, vat facultative) ;
    data       : sortie de vat_mnist.data.load_data ;
    iterations : remplace train.iterations (utile pour un court essai).
    Si data contient un bloc de validation (x_val), sa précision est suivie au fil de l'eau.
    """
    set_seed(seed)
    t, d, vat = config["train"], config["data"], config.get("vat")
    iterations = iterations or t["iterations"]

    model = build_model(config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=t["decay_every"], gamma=t["lr_decay"])
    labeled = infinite_batches(data["x_l"], data["y_l"], batch_size=d["batch_size_l"], seed=seed)
    unlabeled = infinite_batches(data["x_ul"], batch_size=d["batch_size_ul"], seed=seed + 1) if vat else None

    history, start = [], time.time()
    model.train()
    for it in range(1, iterations + 1):
        x_l, y_l = (b.to(device) for b in next(labeled))
        loss_ce = F.cross_entropy(model(x_l), y_l)
        loss = loss_ce
        loss_vat = torch.zeros(())
        if vat:
            (x_ul,) = next(unlabeled)
            loss_vat = vat_loss(model, x_ul.to(device), vat["eps"], vat["xi"], vat["n_power"])
            loss = loss_ce + vat["alpha"] * loss_vat

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if it % t["log_every"] == 0 or it == iterations:
            row = {"iteration": it, "perte_ce": loss_ce.item(), "perte_vat": loss_vat.item(),
                   "precision_train": accuracy(model, data["x_l"], data["y_l"])}
            if "x_val" in data:
                row["precision_val"] = accuracy(model, data["x_val"], data["y_val"])
            history.append(row)
            log(f"  itération {it:6d}/{iterations}  " + "  ".join(
                f"{k} {v:.4f}" for k, v in row.items() if k != "iteration") + f"  ({time.time() - start:.0f} s)")
    return model, history
