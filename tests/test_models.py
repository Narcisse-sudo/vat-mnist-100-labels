"""Tests de models.py : MLP, CNN et construction d'un réseau à partir de sa config."""

import pytest
import torch
from torch import nn

from vat_mnist.models import CNN, MLP, GaussianNoise, build_model, flat_input


def test_mlp():
    m = MLP()
    x = torch.rand(8, 784)
    assert m(x).shape == (8, 10)
    m.eval()
    assert torch.equal(m(x), m(x))
    m.train()
    assert not torch.equal(m(x), m(x))
    n = sum(p.numel() for p in m.parameters())
    assert 1_890_000 < n < 1_900_000


def test_build_model():
    m = build_model("mlp", layer_sizes=[784, 50, 10], noise_std=0.3)
    assert isinstance(m, MLP) and m(torch.rand(4, 784)).shape == (4, 10)
    assert flat_input("mlp")
    with pytest.raises(ValueError, match="modèle inconnu"):
        build_model("resnet")
    with pytest.raises(ValueError, match="modèle inconnu"):
        flat_input("resnet")


def test_cnn_nombre_de_parametres():
    convolutions = sum(n_in * 9 * n_out + n_out for n_in, n_out in ((1, 32), (32, 64), (64, 128)))
    batch_norm = 2 * (32 + 64 + 128)
    dense = (128 * 3 * 3 * 256 + 256) + (256 * 10 + 10)
    assert convolutions + batch_norm + dense == 390_858
    assert sum(p.numel() for p in CNN().parameters()) == 390_858


def test_cnn_tailles_apres_chaque_bloc():
    x, tailles = torch.rand(2, 1, 28, 28), []
    for couche in CNN().eval().features:
        x = couche(x)
        if isinstance(couche, nn.MaxPool2d):
            tailles.append(tuple(x.shape[1:]))
    assert tailles == [(32, 14, 14), (64, 7, 7), (128, 3, 3)]


def test_cnn_forme_et_scores_bruts():
    torch.manual_seed(0)
    sortie = CNN().eval()(torch.rand(8, 1, 28, 28))
    assert sortie.shape == (8, 10)
    assert not torch.allclose(sortie.sum(1), torch.ones(8))  # pas de softmax


@pytest.mark.parametrize("dropout, bruit, aleatoire", [(0.5, 0.0, True), (0.0, 0.5, True), (0.0, 0.0, False)])


def test_cnn_hasard_a_l_apprentissage_seulement(dropout, bruit, aleatoire):
    torch.manual_seed(0)
    model, x = CNN(dropout=dropout, noise_std=bruit), torch.rand(8, 1, 28, 28)
    model.eval()
    assert torch.equal(model(x), model(x))
    model.train()
    assert torch.equal(model(x), model(x)) is not aleatoire


def test_build_model_cnn():
    m = build_model("cnn", noise_std=0.5, dropout=0.5)
    assert isinstance(m, CNN) and not flat_input("cnn")
    assert [c.std for c in m.features if isinstance(c, GaussianNoise)] == [0.5] * 3
