"""Tests de la séparation entraînement / test (scripts/train.py puis scripts/test.py) :
l'entraînement ne touche pas au test, chaque réseau n'est testé qu'une fois, et
chaque réseau a sa ligne dans le fichier de résultats commun.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from vat_mnist import evaluate as E
from vat_mnist.models import REGISTRY, build_model, flat_input

# La phase de test est vérifiée sur un faux jeu de test (voir conftest.py).
pytestmark = pytest.mark.usefixtures("faux_jeu_de_test")

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_script, test_script = load_script("train"), load_script("test")


def run(module, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [f"{module.__name__}.py", *argv])
    module.main()


@pytest.fixture
def config(tmp_path):
    """Config vat avec tous les dossiers dans tmp_path."""
    cfg = yaml.safe_load((ROOT / "configs" / "vat_mlp.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = {k: (tmp_path / k).as_posix() for k in ("checkpoints", "logs", "results", "figures")}
    cfg["paths"]["storage"] = f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}"
    cfg["train"].update(image_every=None)
    path = tmp_path / "vat.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path, cfg


def test_train_puis_test_une_seule_fois(config, monkeypatch, tmp_path):
    path, cfg = config
    calls = []
    real_test_model = test_script.test_model

    def counting_test_model(*args, **kwargs):
        calls.append(args[0])
        return real_test_model(*args, **kwargs)

    # L'entraînement ne doit jamais ouvrir le test.
    monkeypatch.setattr(E, "test_model", lambda *a, **k: pytest.fail("test appelé pendant l'entraînement"))
    run(train_script, monkeypatch, "--config", str(path), "--sans-recherche", "--eps", "1.0",
        "--seeds", "0", "1", "--n-updates", "4")
    manifest = json.loads((tmp_path / "results" / "vat_modeles.json").read_text(encoding="utf-8"))
    assert sorted(manifest) == ["vat_mlp_eps1.0_seed0", "vat_mlp_eps1.0_seed1"]
    assert not (tmp_path / "results" / "resultats.csv").exists()

    monkeypatch.setattr(test_script, "test_model", counting_test_model)
    run(test_script, monkeypatch, "--config", str(path))
    assert len(calls) == 2
    with (tmp_path / "results" / "resultats.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["modele"] for r in rows] == ["vat_mlp_eps1.0_seed0", "vat_mlp_eps1.0_seed1"]
    assert {r["graine"] for r in rows} == {"0", "1"} and all(r["eps"] == "1.0" for r in rows)
    summary = json.loads((tmp_path / "results" / "vat.json").read_text(encoding="utf-8"))
    assert len(summary["runs"]) == 2 and summary["err_std"] is not None

    # Relancer ne reteste rien ; --force reteste.
    run(test_script, monkeypatch, "--config", str(path))
    assert len(calls) == 2
    run(test_script, monkeypatch, "--config", str(path), "--force")
    assert len(calls) == 4
    with (tmp_path / "results" / "resultats.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2          # remplacées, pas ajoutées


def test_test_sans_entrainement_refuse(config, monkeypatch):
    path, _ = config
    with pytest.raises(SystemExit, match="scripts/train.py"):
        run(test_script, monkeypatch, "--config", str(path))


def test_nouveau_reseau_sans_toucher_au_reste(monkeypatch):
    """Un réseau ajouté au registre reçoit sa section model entière, sans autre changement."""
    class Tiny(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(784, width), torch.nn.Linear(width, 10))

        def forward(self, x):
            return self.net(x)

    monkeypatch.setitem(REGISTRY, "tiny", (Tiny, False))
    model = build_model(**{"name": "tiny", "width": 7})
    assert model(torch.rand(2, 1, 28, 28)).shape == (2, 10)
    assert flat_input("tiny") is False
