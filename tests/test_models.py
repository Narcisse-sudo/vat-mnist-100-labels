import pytest
import torch
from vat_mnist.models import MLP, build_model, flat_input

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

if __name__ == "__main__":
    test_mlp()
    test_build_model()
    print("Tests passés")