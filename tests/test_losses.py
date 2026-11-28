import torch

from vat_mnist.losses import _l2_normalize, entropy_loss, frozen_bn_stats, kl_logits, vat_loss
from vat_mnist.models import MLP


def test_normalisation():
    d = _l2_normalize(torch.randn(8, 784))
    assert torch.allclose(d.norm(dim=1), torch.ones(8))    
    d = _l2_normalize(torch.randn(8, 1, 28, 28))
    assert torch.allclose(d.flatten(1).norm(dim=1), torch.ones(8))


def test_kl_et_entropie():
    a = torch.randn(8, 10)
    assert kl_logits(a, a).abs() < 1e-6                   
    assert kl_logits(a, torch.randn(8, 10)) > 0          
    uniforme = entropy_loss(torch.zeros(4, 10))
    assert torch.isclose(uniforme, torch.log(torch.tensor(10.0))) 


def test_bn_gelee():
    model = MLP().train()
    bn = model.hidden[0][1]
    avant = bn.running_mean.clone()
    with frozen_bn_stats(model):
        model(torch.rand(64, 784))
    assert torch.equal(bn.running_mean, avant)              
    assert bn.momentum == 0.1                               


def test_vat_plus_fort_que_rpt():
    torch.manual_seed(0)
    model, x = MLP().train(), torch.rand(256, 784)
    vat = vat_loss(model, x, eps=2.0)
    rpt = vat_loss(model, x, eps=2.0, n_power=0)
    assert vat > 5 * rpt                                    
    vat.backward()
    assert model.out.weight.grad.abs().sum() > 0            