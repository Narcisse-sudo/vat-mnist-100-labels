import torch

from vat_mnist import evaluate as E
from vat_mnist.losses import vat_loss
from vat_mnist.models import MLP, build_model
from vat_mnist.train import train
from vat_mnist.utils import load_config

CONFIG = load_config(E.REPO / "configs" / "vat.yaml")


def test_architecture_de_l_article():
    model = build_model(CONFIG["model"])
    linears = [m for m in model if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [
        (784, 1200), (1200, 600), (600, 300), (300, 150), (150, 10)]
    assert sum(isinstance(m, torch.nn.BatchNorm1d) for m in model) == 4
    assert model(torch.rand(8, 784)).shape == (8, 10)


def test_perte_vat_positive_et_derivable():
    torch.manual_seed(0)
    model = MLP([784, 50, 10])
    loss = vat_loss(model, torch.rand(16, 784), eps=5.0)
    assert loss.item() >= 0
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_perte_vat_nulle_sans_perturbation():
    model = MLP([784, 50, 10]).eval()
    assert vat_loss(model, torch.rand(16, 784), eps=0.0).item() < 1e-6


def test_court_entrainement_sur_donnees_factices():
    torch.manual_seed(0)
    data = {"x_l": torch.rand(100, 784), "y_l": torch.arange(100) % 10,
            "x_ul": torch.rand(300, 784), "x_val": torch.rand(20, 784), "y_val": torch.arange(20) % 10}
    config = {**CONFIG, "train": {**CONFIG["train"], "log_every": 5}}
    _, history = train(config, data, seed=0, iterations=10, log=lambda _: None)
    assert [h["iteration"] for h in history] == [5, 10]
    assert "precision_val" in history[-1]


def test_fichier_de_resultats(tmp_path):
    path = tmp_path / "vat.csv"
    for seed, acc in [(0, 0.98), (1, 0.96), (0, 0.97)]:  # la graine 0 relancée remplace l'ancienne ligne
        E.save_result({"experience": "vat", "graine": seed, "precision_test": acc,
                       "erreur_test": 100 * (1 - acc), "iterations": 10, "duree_s": 1.0}, path)
    assert [r["graine"] for r in E.read_results(path)] == ["0", "1"]
    s = E.summarize(path)
    assert s["n_graines"] == 2
    assert abs(s["precision_moyenne"] - 0.965) < 1e-9
