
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