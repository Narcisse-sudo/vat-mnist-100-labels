"""Test de bout en bout : recherche, entraînement, puis test, puis comparaison,
lancés comme en ligne de commande, avec des configs réduites dans un dossier temporaire."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

# La phase de test est vérifiée sur un faux jeu de test (voir conftest.py).
pytestmark = pytest.mark.usefixtures("faux_jeu_de_test")


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_config(method, tmp_path):
    """Config du projet réduite : très peu de pas, dossiers dans tmp_path."""
    source = {"baseline": "sup_mlp", "vat": "vat_mlp"}[method]
    cfg = yaml.safe_load((ROOT / "configs" / f"{source}.yaml").read_text(encoding="utf-8"))
    cfg["train"].update(seeds=[0, 1], n_updates=10, eval_every=5, log_every=5, checkpoint_every=5,
                        image_every=10, batch_size_ul=32)
    etapes = {"baseline": [{"noise_std": [0.0, 0.5]}], "vat": [{"eps": [1.0, 2.0]}, {"lr": [0.001, 0.002]}]}
    cfg["hpo"].update(etapes=etapes[method], n_updates=10, eval_every=5, image_every=10)
    cfg["paths"] = {"storage": f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}",
                    "checkpoints": str(tmp_path / "ckpt"), "logs": str(tmp_path / "logs"),
                    "results": str(tmp_path / "test"), "figures": str(tmp_path / "figures")}
    path = tmp_path / f"{method}.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def run(script, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [f"{script}.py", *map(str, args)])
    load_script(script).main()


def test_bout_en_bout(tmp_path, monkeypatch):
    baseline, vat = small_config("baseline", tmp_path), small_config("vat", tmp_path)

    run("hpo", monkeypatch, "--config", vat)
    run("hpo", monkeypatch, "--config", baseline)
    run("train", monkeypatch, "--config", vat)
    run("train", monkeypatch, "--config", baseline)
    assert not (tmp_path / "test" / "vat.json").exists()             # pas de test pendant l'entraînement
    run("test", monkeypatch, "--config", vat)                       # test, une seule fois, à la fin
    run("test", monkeypatch, "--config", baseline)

    summary = json.loads((tmp_path / "test" / "vat.json").read_text(encoding="utf-8"))
    assert summary["method"] == "vat" and len(summary["runs"]) == 2
    assert {r["eps"] for r in summary["runs"]} <= {1.0, 2.0}
    assert "test_curve" not in summary["runs"][0]               # test sur le réseau final seul
    assert summary["err_std"] is not None and "f1_macro_mean" in summary
    assert (tmp_path / "test" / "baseline.json").exists()

    run("compare", monkeypatch, "--configs", baseline, vat)
    comparison = tmp_path / "figures" / "comparaison"
    for name in ("erreur_test.png", "choix_eps.png", "vat_matrice_confusion.png",
                 "vat_precision_rappel.png", "baseline_courbes.png"):
        assert (comparison / name).exists(), name
    table = (tmp_path / "test" / "comparaison.md").read_text(encoding="utf-8")
    assert "Baseline" in table and "VAT" in table
    assert (tmp_path / "test" / "comparaison.tex").exists()
