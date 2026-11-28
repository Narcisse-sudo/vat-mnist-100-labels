import torch
from vat_mnist.models import MLP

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

if __name__ == "__main__":
    test_mlp()
    print("Tests passés")

def test_mlp_batchnorm_de_sortie():
    m = MLP(output_batch_norm=True).train()
    x = torch.rand(64, 784)
    out = m(x)
    assert out.shape == (64, 10)
    # En mode entraînement, chaque score de sortie est centré sur le lot.
    assert torch.allclose(out.mean(dim=0), torch.zeros(10), atol=1e-5)
    assert MLP().out_bn is None                               # désactivée par défaut
