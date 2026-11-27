import pytest
import torch

from vat_mnist import evaluate as E
from vat_mnist import experiment as X
from vat_mnist.losses import vat_loss
from vat_mnist.models import MLP, build_model
from vat_mnist.train import load_checkpoint, train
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


def test_reseaux_enregistres_et_rechargeables(tmp_path):
    torch.manual_seed(0)
    data = {"x_l": torch.rand(100, 784), "y_l": torch.arange(100) % 10, "x_ul": torch.rand(300, 784)}
    model, history = train(CONFIG, data, seed=0, iterations=6, checkpoint_every=3, save_dir=tmp_path,
                           log=lambda _: None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["iter_3.pt", "iter_6.pt"]
    reloaded, checkpoint = load_checkpoint(history[-1]["checkpoint"])
    assert checkpoint["iteration"] == 6
    x = torch.rand(5, 784)
    assert torch.allclose(reloaded(x), model.eval()(x))


def test_le_test_est_refuse_a_l_entrainement():
    data = {"x_l": torch.rand(100, 784), "y_l": torch.arange(100) % 10, "x_ul": torch.rand(300, 784),
            "x_test": torch.rand(10, 784)}
    with pytest.raises(ValueError, match="test"):
        train(CONFIG, data, seed=0, iterations=1, log=lambda _: None)


def test_choix_sur_la_validation():
    config = X.set_param(CONFIG, "vat.eps", 2.0)
    assert config["vat"]["eps"] == 2.0 and CONFIG["vat"]["eps"] == 5.0  # l'original n'est pas modifié
    with pytest.raises(KeyError):
        X.set_param(CONFIG, "vat.epsilon", 2.0)
    rows = [{"valeur": v, "bloc": b, "iteration": it, "precision_val": acc}
            for v, it, accs in [("2.0", 100, [0.8, 0.9]), ("5.0", 100, [0.9, 0.9]), ("5.0", 200, [0.9, 0.9]),
                                ("8.0", 100, [1.0])]  # 8.0 : un seul bloc, donc ignoré
            for b, acc in enumerate(accs)]
    table = X.summarize_validation(rows, folds=[0, 1])
    assert [(r["valeur"], r["iteration"]) for r in table] == [("2.0", 100), ("5.0", 100), ("5.0", 200)]
    best = X.best_choice(table)
    assert (best["valeur"], best["iteration"]) == ("5.0", 100)  # égalité : le moins d'itérations


def test_fichier_de_resultats(tmp_path):
    path = tmp_path / "vat.csv"
    rows = [("validation_croisee", 0, 0.98), ("validation_croisee", 1, 0.96), ("validation_croisee", 0, 0.97),
            ("sans_validation", 0, 0.95)]  # la graine 0 relancée remplace l'ancienne ligne
    for scenario, seed, acc in rows:
        E.save_result({"experience": "vat", "scenario": scenario, "modele": f"graine_{seed}", "graine": seed,
                       "precision_test": acc, "erreur_test": 100 * (1 - acc), "iterations": 10}, path)
    assert len(E.read_results(path)) == 3
    s = E.summarize(path)
    assert s["validation_croisee"]["n"] == 2
    assert abs(s["validation_croisee"]["precision_moyenne"] - 0.965) < 1e-9
    assert s["sans_validation"]["precision_ecart_type"] == 0.0


def test_courbes_enregistrees(tmp_path):
    history = [{"iteration": i, "perte_ce": 1 / i, "perte_vat": 0.1, "precision_train": 0.9, "precision_val": 0.8}
               for i in (1, 2, 3)]
    E.plot_curves(history, tmp_path / "a" / "courbes.png", title="essai")
    table = [{"valeur": "5.0", "iteration": 1, "precision_val_moyenne": 0.8, "precision_val_ecart_type": 0.1}]
    E.plot_validation(table, tmp_path / "validation.png", param="vat.eps")
    assert (tmp_path / "a" / "courbes.png").stat().st_size > 0
    assert (tmp_path / "validation.png").stat().st_size > 0


def test_decoupage_imbrique_sans_fuite():
    folds = [set(f.tolist()) for f in X.load_folds(0)]
    simple = X.data_for(CONFIG, 0, val_fold=2)
    assert (len(simple["y_l"]), len(simple["y_val"]), len(simple["x_ul"])) == (80, 20, 39_980)
    d = X.data_for(CONFIG, 0, val_fold=1, excluded_folds=[3])
    appris, val, non_etiq = (set(d[k].tolist()) for k in ("idx_l", "idx_val", "idx_ul"))
    assert (len(appris), len(val), len(non_etiq)) == (60, 20, 39_960)
    assert val == folds[1]
    assert not (appris | val | non_etiq) & folds[3]  # le bloc externe n'est vu nulle part
    assert not appris & val and not non_etiq & val
    assert "x_test" not in d
