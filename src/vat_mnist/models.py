"""Architectures : MLP (784-1200-600-300-150-10, comme dans l'article) et CNN.

Le MLP est partagé par toutes les méthodes (baseline, VAT, RPT...) : la comparaison
n'est juste que si seul l'apprentissage change, pas le réseau. On le construit
toujours avec build_model(config["model"]).
"""

import torch.nn as nn


class MLP(nn.Sequential):
    """Couches pleines ; après chaque couche cachée : BatchNorm puis ReLU.

    layer_sizes      : [784, 1200, 600, 300, 150, 10] dans l'article (entrée ... sortie) ;
    output_batch_norm: BatchNorm aussi sur les 10 sorties (scores avant softmax).
    La sortie est le vecteur des 10 scores (logits), sans softmax.
    """

    def __init__(self, layer_sizes, output_batch_norm=False):
        if len(layer_sizes) < 2:
            raise ValueError(f"layer_sizes={layer_sizes} : il faut au moins l'entrée et la sortie")
        layers = []
        pairs = list(zip(layer_sizes[:-1], layer_sizes[1:]))
        for n_in, n_out in pairs[:-1]:
            layers += [nn.Linear(n_in, n_out), nn.BatchNorm1d(n_out), nn.ReLU()]
        n_in, n_out = pairs[-1]
        layers.append(nn.Linear(n_in, n_out))
        if output_batch_norm:
            layers.append(nn.BatchNorm1d(n_out))
        super().__init__(*layers)


def build_model(model_config):
    """Construit le réseau décrit par la section `model` d'un fichier de configs/."""
    name = model_config["name"]
    if name == "mlp":
        return MLP(model_config["layer_sizes"], model_config.get("output_batch_norm", False))
    raise ValueError(f"modèle inconnu : {name!r} (disponible : 'mlp')")
