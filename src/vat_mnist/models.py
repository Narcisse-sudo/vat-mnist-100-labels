"""Architectures : MLP (784-1200-600-300-150-10, comme dans l'article) et CNN."""

import torch
import torch.nn as nn


class GaussianNoise(nn.Module):
    """Bruit gaussien additif, à l'apprentissage seulement."""

    def __init__(self, std):
        super().__init__()
        self.std = std

    def forward(self, x):
        if self.training and self.std > 0:
            return x + self.std * torch.randn_like(x)
        return x


class MLP(nn.Module):
    """Perceptron multicouche : Linear, BatchNorm, ReLU et bruit gaussien par couche cachée.

    Un dropout est ajouté à chaque couche cachée si ``dropout`` est positif. La sortie
    donne les 10 scores bruts (sans softmax).
    """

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


class CNN(nn.Module):
    """CNN à trois blocs, adapté aux images 1 x 28 x 28.

    Architecture du TP de transfert d'apprentissage du cours. Chaque bloc : convolution
    3 x 3 de marge 1, BatchNorm, ReLU, bruit gaussien, max pooling 2 x 2, soit
    28 -> 14 -> 7 -> 3. Classifieur : 1152 -> 256, ReLU, dropout, 256 -> 10 scores.

    Si ``dropout2d`` est positif, un dropout spatial (qui éteint des cartes de
    caractéristiques entières) est ajouté après le bruit de chaque bloc. À 0, la couche
    n'existe pas : les anciens points de reprise se rechargent tels quels.
    """

    IMAGE_SIZE = 28

    def __init__(self, channels=(32, 64, 128), hidden_size=256, noise_std=0.0, dropout=0.5,
                 dropout2d=0.0):
        super().__init__()
        blocks, n_in, size = [], 1, self.IMAGE_SIZE
        for n_out in channels:
            blocks += [
                nn.Conv2d(n_in, n_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(n_out),
                nn.ReLU(),
                GaussianNoise(noise_std),
            ]
            if dropout2d > 0:
                blocks.append(nn.Dropout2d(dropout2d))
            blocks.append(nn.MaxPool2d(2))
            n_in, size = n_out, size // 2
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_in * size * size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _mlp(layer_sizes=(784, 1200, 600, 300, 150, 10), noise_std=0.0, dropout=0.0):
    return MLP(sizes=list(layer_sizes), noise_std=noise_std, dropout=dropout)


# Réseaux disponibles : nom -> (constructeur, entrée aplatie en vecteurs de 784 ?).
# Pour ajouter un réseau : écrire son constructeur, qui reçoit en arguments
# nommés les autres clés de sa section ``model``, et l'ajouter ici. Rien d'autre à
# changer : l'entraînement, la recherche et le test passent la section ``model`` entière.
REGISTRY = {"mlp": (_mlp, True), "cnn": (CNN, False)}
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
        ``noise_std`` (bruit gaussien des couches cachées), ``dropout``. Pour le
        CNN : ``channels``, ``hidden_size``, ``noise_std``, ``dropout`` et, facultatif,
        ``dropout2d`` (dropout spatial après chaque bloc convolutif).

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
