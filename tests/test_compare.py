"""Tests de la comparaison finale (scripts/compare.py), sur des résultats fabriqués."""

import csv
import json
import shutil
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

from vat_mnist.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def compare():
    spec = spec_from_file_location("compare", ROOT / "scripts" / "compare.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_run(seed, wrong, eps=None):
    """Réseau qui prend ``wrong`` images de 9 pour des 4 et une image de 5 pour un 3 (sur 1 000)."""
    cm = np.eye(10, dtype=int) * 100
    cm[9, 9] -= wrong
    cm[9, 4] += wrong
    cm[5, 5] -= 1
    cm[5, 3] += 1
    return {"seed": seed, "eps": eps, "test_err": (wrong + 1) / 1000, "train_curve": [],
            "metrics": {"confusion_matrix": cm.tolist()}}


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.reader(f))


def test_configs_par_defaut(compare):
    paths = [ROOT / p for p in compare.DEFAULT_CONFIGS]
    assert len(set(paths)) == 11 and all(p.exists() for p in paths)
    labels = [compare.config_label(p, load_config(p)) for p in paths]
    assert len(set(labels)) == 11
    assert not any("[" in label for label in labels)
    assert {p.stem for p in paths} >= compare.VARIANTS | set(compare.CONFIG_LABELS)


def test_tableau_par_chiffre(compare):
    header, lines = compare.digit_table([("VAT (MLP)", [fake_run(0, 10), fake_run(1, 20)])])
    line = dict(zip(header, lines[0]))
    assert line["9"] == "15.0" and line["5"] == "1.0" and line["0"] == "0.0"
    assert line["Total"] == "16.0"
    assert line["Confusions principales"] == "9 → 4 (15.0) ; 5 → 3 (1.0)"


def test_tableau_par_graine_avec_graine_absente(compare):
    header, lines = compare.seed_table([("A", [fake_run(1, 19), fake_run(0, 9)]), ("B", [fake_run(1, 29)])])
    assert header == ["Méthode", "Graine 0", "Graine 1"]
    assert lines == [["A", "1.00", "2.00"], ["B", "-", "3.00"]]


def test_comparaison_complete(compare, tmp_path, monkeypatch):
    """Chaque config est lue dans son dossier ; la variante reste hors du tableau principal."""
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    for i, path in enumerate(compare.DEFAULT_CONFIGS):
        cfg = load_config(path)
        runs = [fake_run(s, 10 * i + s) for s in range(2)]
        summary = {"runs": runs, "err_mean": float(i), "err_std": 0.1, "acc_mean": 100.0 - i, "acc_std": 0.1,
                   "f1_macro_mean": 0.9, "f1_macro_std": 0.01}
        out = Path(cfg["paths"]["results"]) / f"{path.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["compare.py"])
    compare.main()

    results, figures = Path("results/test"), Path("results/figures/comparaison")
    main_rows = {r[0]: float(r[3]) for r in read_csv(results / "comparaison.csv")[1:]}
    assert len(main_rows) == 10
    order = [p.stem for p in compare.DEFAULT_CONFIGS]
    assert main_rows["RPT (MLP)"] == order.index("rpt_mlp_iter")
    assert main_rows["RPT (CNN)"] == order.index("rpt_cnn_large")
    assert [r[0] for r in read_csv(results / "comparaison_variantes.csv")[1:]] == ["RPT, version longue (MLP)"]
    mlp = [r[0] for r in read_csv(results / "comparaison_mlp.csv")[1:]]
    cnn = [r[0] for r in read_csv(results / "comparaison_cnn.csv")[1:]]
    assert len(mlp) == len(cnn) == 5 and mlp + cnn == list(main_rows)
    assert len(read_csv(results / "erreurs_par_graine.csv")) == 12
    assert len(read_csv(results / "erreurs_par_chiffre.csv")) == 12
    for name in ("erreur_test", "erreur_test_mlp", "erreur_test_cnn"):
        assert (figures / f"{name}.png").exists()


def test_courbe_eps_reunit_les_deux_grilles(compare, monkeypatch):
    grids = {"rpt_cnn": [1.0, 8.0], "rpt_cnn_large": [12.0, 20.0], "rpt_mlp": [0.5, 5.0]}

    def fake_search(path, cfg, seed):
        trials = [{"valeurs": {"eps": e}, "ce": e / 100} for e in grids[Path(path).stem]]
        return None, None, {"etapes": [{"reglages": ["eps"], "essais": trials}]}

    monkeypatch.setattr(compare, "load_search", fake_search)
    paths = [ROOT / "configs" / f"{stem}.yaml" for stem in ("rpt_cnn_large", "rpt_cnn", "rpt_mlp_iter", "rpt_mlp")]
    curves = compare.eps_curves([(p, load_config(p)) for p in paths])  # rpt_mlp_iter : ε fixé, pas de courbe
    assert list(curves["CNN"]) == ["RPT"]
    assert [eps for eps, _, _ in curves["CNN"]["RPT"]] == [1.0, 8.0, 12.0, 20.0]
    assert list(curves["MLP"]) == ["RPT, version longue"]
