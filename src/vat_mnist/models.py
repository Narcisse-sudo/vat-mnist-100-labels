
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
    """MLP : Linear -> BatchNorm -> ReLU -> bruit gaussien (-> dropout) par couche cachée.

    Avec ``output_batch_norm=True``, une BatchNorm est aussi appliquée aux
    scores de sortie (logits) : en mode entraînement, le score de chaque chiffre
    est normalisé sur le lot, ce qui empêche un chiffre d'avoir des scores bas
    (ou hauts) partout.
    """

    def __init__(self, sizes=(784, 1200, 600, 300, 150, 10), noise_std=0.5, dropout=0.0,
                 output_batch_norm=False):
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
        self.out_bn = nn.BatchNorm1d(sizes[-1]) if output_batch_norm else None

    def forward(self, x):
        for layer in self.hidden:
            x = layer(x)
        x = self.out(x)
        return self.out_bn(x) if self.out_bn is not None else x         