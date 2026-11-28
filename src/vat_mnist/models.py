
import torch
import torch.nn as nn


class GaussianNoise(nn.Module):
    """Bruit gaussien additif"""
    def __init__(self, std):
        super().__init__()
        self.std = std

    def forward(self, x):
        if self.training and self.std > 0:
            return x + self.std * torch.randn_like(x)
        return x


class MLP(nn.Module):
    def __init__(self, sizes=(784, 1200, 600, 300, 150, 10), noise_std=0.5, dropout=0.0):
        super().__init__()
        self.hidden = nn.ModuleList()
        for n_in, n_out in zip(sizes[:-2], sizes[1:-1]):
            block = [nn.Linear(n_in, n_out), 
                     nn.BatchNorm1d(n_out), 
                     nn.ReLU(),
                     GaussianNoise(noise_std)]
            if dropout > 0:
                block.append(nn.Dropout(dropout))
            self.hidden.append(nn.Sequential(*block))
        self.out = nn.Linear(sizes[-2], sizes[-1])

    def forward(self, x):
        for layer in self.hidden:
            x = layer(x)
        return self.out(x)


def _mlp(layer_sizes=(784, 1200, 600, 300, 150, 10), noise_std=0.0, dropout=0.0):
    return MLP(sizes=list(layer_sizes), noise_std=noise_std, dropout=dropout)


# Réseaux disponibles : nom -> (constructeur, entrée aplatie en vecteurs de 784 ?).
# Pour ajouter un réseau (ex. le CNN) : écrire son constructeur, qui reçoit en arguments
# nommés les autres clés de sa section ``model``, et l'ajouter ici. Rien d'autre à
# changer : l'entraînement, la recherche et le test passent la section ``model`` entière.
REGISTRY = {"mlp": (_mlp, True)}
MODELS = tuple(REGISTRY)


def build_model(name="mlp", **options):
    """Construit le réseau décrit par la section ``model`` d'une config.

    S'appelle avec la section entière : ``build_model(**cfg["model"])``.

    Parameters
    ----------
    name : str
        Nom du réseau, parmi ``MODELS``.
    **options
        Les autres clés de la section ``model``, propres au réseau. Pour le MLP :
        ``layer_sizes`` (tailles des couches, entrée et sortie comprises),
        ``noise_std`` (bruit gaussien des couches cachées), ``dropout``.

    Returns
    -------
    torch.nn.Module
    """
    if name not in REGISTRY:
        raise ValueError(f"modèle inconnu : {name!r} (disponibles : {', '.join(MODELS)})")
    return REGISTRY[name][0](**options)


def flat_input(name):
    """True si le réseau prend des vecteurs de 784, False s'il prend des images (1, 28, 28)."""
    if name not in REGISTRY:
        raise ValueError(f"modèle inconnu : {name!r} (disponibles : {', '.join(MODELS)})")
    return REGISTRY[name][1]