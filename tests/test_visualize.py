"""Tests de visualize.py : les figures se construisent et la perturbation est correcte."""

import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from vat_mnist import visualize as V
from vat_mnist.models import MLP


@pytest.fixture
def model_and_images():
    torch.manual_seed(0)
    return MLP().train(), torch.rand(6, 784)


def test_perturbation_norme_et_effets(model_and_images):
    model, x = model_and_images
    rng_before = torch.get_rng_state()
    r = V.virtual_adversarial_perturbation(model, x, eps=2.0)
    assert torch.allclose(r.norm(dim=1), torch.full((6,), 2.0), atol=1e-4)  
    assert torch.equal(torch.get_rng_state(), rng_before) 
    assert model.training                                  
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(r, V.virtual_adversarial_perturbation(model, x, eps=2.0))  


def test_perturbation_adverse_plus_forte_qu_aleatoire(model_and_images):
    model, x = model_and_images
    def change(n_power):
        r = V.virtual_adversarial_perturbation(model, x, eps=2.0, n_power=n_power)
        return (V._probs(model, x) - V._probs(model, x + r)).abs().sum().item()
    assert change(1) > change(0)                          


def test_figures(model_and_images):
    model, x = model_and_images
    probs, y = V._probs(model, x), torch.arange(6)
    rng = np.random.default_rng(0)
    y_np, p_np = rng.integers(0, 10, 200), rng.dirichlet(np.ones(10), 200)
    figures = [
        V.prediction_grid(x, probs, y, n_cols=3),
        V.prediction_grid(x, probs),                       
        V.perturbation_figure(model, x[:3], eps=2.0, labels=y[:3]),
        V.perturbation_figure(model, x[:2], eps=2.0, n_power=0),
        V.confusion_figure(np.eye(10, dtype=int) * 5),
        V.pr_curves_figure(y_np, p_np),
        V.learning_curves_figure([{"step": 1, "train_err": 0.5, "train_ce": 1.0}],
                                 [{"step": 1, "err": 0.6, "ce": 1.2}], [{"step": 1, "err": 0.4, "ce": 0.9}]),
        V.comparison_figure([{"method": "VAT", "err_mean": 2.0, "err_std": 0.1},
                             {"method": "Baseline", "err_mean": 20.0, "err_std": None}]),
        V.methods_curves_figure({"VAT": [{"step": 1, "err": 0.1}, {"step": 2, "err": 0.05}]}),
        V.eps_curve_figure({"VAT": [(1.0, 0.5, True), (3.0, 0.7, False)]}),
        V.cv_curves_figure({"ε = 1.0": [[{"step": 1, "err": 0.2, "ce": 0.5}]] * 2,
                            "ε = 3.0": [[{"step": 1, "err": 0.3, "ce": 0.6}]]}),
    ]
    assert all(isinstance(f, Figure) for f in figures)
    for f in figures:
        f.canvas.draw()                                    
