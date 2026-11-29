"""CNN dans la chaîne commune : configurations, résultats distincts de ceux du MLP,
formes des images et déroulement complet des scripts."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.models import flat_input
from vat_mnist.utils import experiment_name, load_config, train_settings

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
METHODS = ["sup", "rpt", "vat", "vatent"]


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("method", METHODS)
def test_configs_cnn_valides_et_alignees_sur_le_mlp(method):
    mlp = load_config(CONFIGS / f"{method}_mlp.yaml")
    cnn = load_config(CONFIGS / f"{method}_cnn.yaml")
    assert mlp["model"]["name"] == "mlp" and cnn["model"]["name"] == "cnn"
    for section in set(mlp) - {"model", "hpo"}:
        assert cnn[section] == mlp[section], section  # seul le réseau change
    # Mêmes réglages de recherche (étapes propres au CNN vérifiées dans test_recherche) ;
    # chaque réseau reprend les réglages de son propre VAT.
    assert {k: v for k, v in cnn["hpo"].items() if k not in ("reprend", "etapes")} \
        == {k: v for k, v in mlp["hpo"].items() if k not in ("reprend", "etapes")}
    for cfg, network in ((mlp, "mlp"), (cnn, "cnn")):
        assert cfg["hpo"]["reprend"] == (f"vat_{network}.yaml" if method in ("rpt", "vatent") else None)
    settings = train_settings(cnn)
    assert settings["model_config"] == cnn["model"]
    assert set(settings) <= set(T._train_run.__code__.co_varnames)
    assert experiment_name(mlp) == f"{method}_mlp" and experiment_name(cnn) == f"{method}_cnn"


@pytest.mark.parametrize("model", [{"name": "autre"}, {"layer_sizes": [784, 10]},
                                   {"name": "cnn", "layer_sizes": [784, 10]}])
def test_config_reseau_refuse(tmp_path, model):
    cfg = yaml.safe_load((CONFIGS / "vat_mlp.yaml").read_text(encoding="utf-8"))
    cfg["model"] = {**model, "noise_std": 0.0, "dropout": 0.0}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize("model_name", ["mlp", "cnn"])
def test_forme_des_images_incompatible_refusee(model_name):
    data = D.load_data(seed=0, fold=0, flatten=not flat_input(model_name))
    with pytest.raises(ValueError, match="incompatible"):
        T.train_run(data, "baseline", seed=0, model_config={"name": model_name}, n_updates=2)


def test_point_de_reprise_d_un_autre_reseau_refuse(tmp_path):
    checkpoint = tmp_path / "point.pt"
    options = {"n_updates": 2, "batch_size_l": 16, "checkpoint_path": checkpoint}
    T.train_run(D.load_data(seed=0), "baseline", seed=0, **options)
    with pytest.raises(ValueError, match="autre entraînement"):
        T.train_run(D.load_data(seed=0, flatten=False), "baseline", seed=0,
                    model_config={"name": "cnn"}, **options)


def test_bout_en_bout_cnn_sans_ecraser_le_mlp(tmp_path, monkeypatch):
    """Recherche, entraînement, test et comparaison avec le CNN, sur un faux test."""
    x_train, y_train, _, _ = D.verify_data()
    g = torch.Generator().manual_seed(0)
    fake_x = torch.randint(0, 256, (100, 28, 28), dtype=torch.uint8, generator=g)
    fake_y = torch.arange(100) % 10
    monkeypatch.setattr(D, "verify_data",
                        lambda root=None, download=True: (x_train, y_train, fake_x, fake_y))

    def small_config(name):
        cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
        cfg["train"].update(seeds=[0], n_updates=4, eval_every=2, log_every=2, checkpoint_every=2,
                            image_every=4, batch_size_l=16, batch_size_ul=16)
        premiere = {"noise_std": [0.0, 0.5]} if name.startswith("sup") else {"eps": [1.0, 2.0]}
        cfg["hpo"].update(etapes=[premiere], n_updates=4, eval_every=2, image_every=4)
        cfg["paths"] = {"storage": f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}",
                        "checkpoints": str(tmp_path / "ckpt"), "logs": str(tmp_path / "logs"),
                        "results": str(tmp_path / "test"), "figures": str(tmp_path / "figures")}
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        return path

    def run(script, *args):
        monkeypatch.setattr(sys, "argv", [f"{script}.py", *map(str, args)])
        load_script(script).main()

    mlp = small_config("sup_mlp")
    run("hpo", "--config", mlp)
    run("train", "--config", mlp)
    run("test", "--config", mlp)
    mlp_results = (tmp_path / "test" / "sup_mlp.json").read_text(encoding="utf-8")
    sup, vat = small_config("sup_cnn"), small_config("vat_cnn")
    run("hpo", "--config", vat)
    run("hpo", "--config", sup)
    for config in (vat, sup):
        run("train", "--config", config)
        run("test", "--config", config)
    run("compare", "--configs", sup, vat)

    assert (tmp_path / "test" / "sup_mlp.json").read_text(encoding="utf-8") == mlp_results
    assert [r["model"]["name"] for r in json.loads(mlp_results)["runs"]] == ["mlp"]
    summary = json.loads((tmp_path / "test" / "vat_cnn.json").read_text(encoding="utf-8"))
    assert [r["model"]["name"] for r in summary["runs"]] == ["cnn"]
    assert (tmp_path / "ckpt" / "sup_cnn_seed0.pt").exists()
    assert (tmp_path / "figures" / "comparaison" / "vat_cnn_matrice_confusion.png").exists()
    table = (tmp_path / "test" / "comparaison.md").read_text(encoding="utf-8")
    assert "(CNN)" in table and "Meilleure" not in table
