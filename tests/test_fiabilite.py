"""Un résultat n'est repris, regroupé ou affiché que s'il correspond aux réglages et aux
données demandés."""

import importlib.util
import sys
from pathlib import Path

import optuna
import pytest
import torch
import yaml

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.utils import load_config, train_settings

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(monkeypatch):
    """Lance un script comme en ligne de commande, avec un faux test."""
    x_train, y_train, _, _ = D.verify_data()
    g = torch.Generator().manual_seed(0)
    fake_x = torch.randint(0, 256, (100, 28, 28), dtype=torch.uint8, generator=g)
    monkeypatch.setattr(D, "verify_data",
                        lambda root=None, download=True: (x_train, y_train, fake_x, torch.arange(100) % 10))

    def launch(script, *args):
        monkeypatch.setattr(sys, "argv", [f"{script}.py", *map(str, args)])
        load_script(script).main()

    return launch


def config(tmp_path, method="vat", noise_std=0.0, n_updates=4, grid=(1.0,)):
    source = {"baseline": "sup_mlp", "vat": "vat_mlp"}[method]
    cfg = yaml.safe_load((CONFIGS / f"{source}.yaml").read_text(encoding="utf-8"))
    cfg["model"]["noise_std"] = noise_std
    cfg["train"].update(seeds=[0], n_updates=n_updates, eval_every=2, log_every=2, checkpoint_every=2,
                        image_every=None, batch_size_l=16, batch_size_ul=16)
    premiere = {"noise_std": [0.0]} if method == "baseline" else {"eps": list(grid)}
    cfg["hpo"].update(etapes=[premiere], n_updates=n_updates, eval_every=2, image_every=None)
    cfg["paths"] = {"storage": f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}",
                    "checkpoints": str(tmp_path / "ckpt"), "logs": str(tmp_path / "logs"),
                    "results": str(tmp_path / "res"), "figures": str(tmp_path / "fig")}
    path = tmp_path / f"{method}.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def test_resume_sans_melange_de_campagnes(tmp_path, run):
    path = config(tmp_path)
    train = ["train", "--config", path, "--sans-recherche"]
    run(*train, "--eps", 1.0)
    run(*train, "--eps", 1.0, "--seeds", 1)  # autre graine : même campagne
    for options in (["--eps", 2.0], ["--eps", 1.0, "--n-updates", 6]):
        with pytest.raises(SystemExit, match="campagnes"):
            run(*train, *options)
    config(tmp_path, noise_std=0.5)
    with pytest.raises(SystemExit, match="campagnes"):
        run(*train, "--eps", 1.0)


def test_reseau_modifie_apres_son_test_signale(tmp_path, run):
    path = config(tmp_path, method="baseline")
    run("train", "--config", path, "--sans-recherche")
    run("test", "--config", path)
    run("test", "--config", path)  # inchangé : rien à refaire
    for file in [*(tmp_path / "ckpt").glob("*.pt"), tmp_path / "res" / "baseline_modeles.json"]:
        file.unlink()
    path = config(tmp_path, method="baseline", n_updates=8)
    run("train", "--config", path, "--sans-recherche")
    with pytest.raises(SystemExit, match="modifiés depuis leur test"):
        run("test", "--config", path)


def test_recherche_reprise_seulement_avec_les_memes_reglages(tmp_path, run):
    path = config(tmp_path)
    run("hpo", "--config", path)
    run("hpo", "--config", path)  # mêmes réglages : rien à refaire
    for options in ({"noise_std": 0.5}, {"n_updates": 6}, {"grid": (1.0, 2.0)}):
        with pytest.raises(SystemExit, match="autres réglages"):
            run("hpo", "--config", config(tmp_path, **options))


@pytest.mark.parametrize("key, value", [(("model", "noise_std"), 0.0), (("train", "lr"), 0.001),
                                        (("method", "n_power"), 2)])
def test_validation_imbriquee_refuse_d_autres_reglages(tmp_path, monkeypatch, key, value):
    nested = load_script("nested")
    def fake_train_run(*args, checkpoint_path, n_updates, **kwargs):
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": {}, "config": {"n_updates": n_updates}, "step": n_updates, "history": []},
                   checkpoint_path)
        return None, [{"step": n_updates, "ce": 0.1, "err": 0.0}]

    monkeypatch.setattr(nested, "train_run", fake_train_run)
    monkeypatch.setattr(nested, "evaluate", lambda *a, **k: {"ce": 0.1, "err": 0.0})
    cfg = load_config(CONFIGS / "vat_mlp.yaml")
    cfg["paths"]["checkpoints"] = str(tmp_path / "ckpt")
    path = tmp_path / "imbriquee.json"
    nested.NestedCV(cfg, path).run()
    cfg[key[0]][key[1]] = value
    with pytest.raises(ValueError, match="autre recherche"):
        nested.NestedCV(cfg, path)


@pytest.mark.parametrize("other", [{"fold": 2}, {"fold": None}, {"fold": 0, "seed": 1}])
def test_point_de_reprise_d_autres_donnees_refuse(tmp_path, other):
    checkpoint = tmp_path / "point.pt"
    options = {"n_updates": 2, "batch_size_l": 16, "checkpoint_path": checkpoint}
    T.train_run(D.load_data(seed=0, fold=0), "baseline", seed=0, **options)
    T.train_run(D.load_data(seed=0, fold=0), "baseline", seed=0, **options)  # mêmes données : relu
    with pytest.raises(ValueError, match="autre entraînement"):
        T.train_run(D.load_data(**{"seed": 0, **other}), "baseline", seed=0, **options)


def test_nombre_d_iterations_de_puissance():
    data = D.load_data(seed=0, fold=0)

    def weights(method, n_power):
        model, _ = T.train_run(data, method, seed=0, eps=2.0, n_power=n_power, n_updates=3,
                               batch_size_l=16, batch_size_ul=16)
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    assert not torch.equal(weights("vat", 1), weights("vat", 2))
    assert torch.equal(weights("rpt", 1), weights("rpt", 2))  # RPT : direction au hasard
    assert train_settings(load_config(CONFIGS / "vat_mlp.yaml"))["n_power"] == 1


@pytest.mark.parametrize("value", [0, 1.5])
def test_nombre_d_iterations_invalide_refuse(tmp_path, value):
    cfg = yaml.safe_load((CONFIGS / "vat_mlp.yaml").read_text(encoding="utf-8"))
    cfg["method"]["n_power"] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="n_power"):
        load_config(path)
