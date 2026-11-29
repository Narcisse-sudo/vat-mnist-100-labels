"""Réglages communs aux tests."""

import pytest
import torch

from vat_mnist import data as D


@pytest.fixture
def faux_jeu_de_test(monkeypatch):
    """Remplace le jeu de test officiel par des images au hasard (200, soit 20 par chiffre).

    La phase de test se vérifie ainsi sans mesurer un réseau sur le jeu de test.
    """
    x_train, y_train, _, _ = D.verify_data()
    generator = torch.Generator().manual_seed(0)
    x_test = torch.randint(0, 256, (200, 28, 28), dtype=torch.uint8, generator=generator)
    y_test = torch.arange(200) % 10
    monkeypatch.setattr(D, "verify_data", lambda root=None, download=True: (x_train, y_train, x_test, y_test))
