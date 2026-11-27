"""Boucle d'entraînement commune (baseline supervisée et semi-supervisée).

À chaque itération : un mini-lot d'images étiquetées (perte d'entropie croisée)
et, si la config a une section `vat`, un mini-lot d'images non étiquetées
(perte VAT, pondérée par alpha). Sans section `vat`, c'est la baseline : seules
les images étiquetées servent.

Pas d'apprentissage comme dans l'article : Adam, multiplié par lr_decay toutes
les decay_every itérations.

La boucle ne voit jamais le test : elle ne reçoit que les données d'apprentissage
et, en validation croisée, le bloc de validation.
"""

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from vat_mnist.data import infinite_batches
from vat_mnist.evaluate import accuracy
from vat_mnist.losses import vat_loss
from vat_mnist.models import build_model
from vat_mnist.utils import set_seed


def save_checkpoint(path, model, config, **info):
    """Enregistre le réseau avec sa config : load_checkpoint le reconstruit sans autre fichier."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state_dict": model.state_dict(), **info}, path)


def load_checkpoint(path, device="cpu"):
    """Renvoie (réseau en mode évaluation, contenu du fichier)."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(checkpoint["config"]["model"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def train(config, data, seed, device="cpu", iterations=None, checkpoint_every=None, save_dir=None, log=print):
    """Entraîne un réseau neuf et le renvoie avec l'historique des mesures.

    config           : contenu d'un fichier de configs/ (sections data, model, train, vat facultative) ;
    data             : données d'apprentissage (x_l, y_l, x_ul), et x_val, y_val en validation ; jamais le test ;
    iterations       : remplace train.iterations ;
    checkpoint_every : si save_dir est donné, le réseau est enregistré (save_dir/iter_<n>.pt) toutes les
                       checkpoint_every itérations ; la dernière l'est toujours.
    Les mesures (pertes, précision sur les images étiquetées et sur la validation) sont prises
    toutes les train.log_every itérations : ce sont les points des courbes d'apprentissage.
    """
    if "x_test" in data:
        raise ValueError("le test ne doit pas être donné à l'entraînement")
    set_seed(seed)
    t, d, vat = config["train"], config["data"], config.get("vat")
    iterations = iterations or t["iterations"]
    checkpoint_every = checkpoint_every or iterations

    model = build_model(config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=t["decay_every"], gamma=t["lr_decay"])
    # avec 60 labels (validation croisée imbriquée), le mini-lot est ramené à 60 au lieu de 64
    batch_size_l = min(d["batch_size_l"], len(data["y_l"]))
    labeled = infinite_batches(data["x_l"], data["y_l"], batch_size=batch_size_l, seed=seed)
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

        save = it % checkpoint_every == 0 or it == iterations
        if save or it % t["log_every"] == 0:
            row = {"iteration": it, "perte_ce": loss_ce.item(), "perte_vat": loss_vat.item(),
                   "precision_train": accuracy(model, data["x_l"], data["y_l"])}
            if "x_val" in data:
                row["precision_val"] = accuracy(model, data["x_val"], data["y_val"])
            if save and save_dir is not None:
                row["checkpoint"] = str(Path(save_dir) / f"iter_{it}.pt")
                save_checkpoint(row["checkpoint"], model, config, seed=seed, iteration=it)
            history.append(row)
            log(f"  itération {it:6d}/{iterations}  " + "  ".join(
                f"{k} {v:.4f}" for k, v in row.items() if isinstance(v, float))
                + f"  ({time.time() - start:.0f} s)")
    return model, history
