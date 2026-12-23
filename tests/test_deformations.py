"""Tests des déformations des images étiquetées (baseline) et de leur config."""

import copy
from pathlib import Path

import pytest
import torch
import yaml

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.utils import load_config, train_settings

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "regularisation" / "sup_mlp_deformations.yaml"
AMPLITUDES = {"rotation": 15.0, "zoom": 0.1, "inclinaison": 0.2, "decalage": 2.0}
FAST = dict(n_updates=6, eval_every=3, log_every=3, batch_size_l=32, batch_size_ul=32)


@pytest.fixture(scope="module")
def data_fold0():
    return D.load_data(seed=0, fold=0)


def same_weights(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


# --------------------------------------------------------------------------- #
# random_deformation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", [(8, 784), (8, 1, 28, 28)])
def test_forme_et_pixels_conserves(shape):
    x = torch.rand(shape)
    out = T.random_deformation(x, **AMPLITUDES)
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1 + 1e-6
    assert not torch.allclose(out, x)


def test_amplitudes_nulles_sans_effet():
    x = torch.rand(8, 784)
    assert torch.allclose(T.random_deformation(x), x, atol=1e-4)


def positions(x):
    """Centre de masse (ligne, colonne) de chaque image."""
    images, grid = x.reshape(-1, 28, 28), torch.arange(28.0)
    mass = images.sum((1, 2))
    return (images.sum(2) @ grid) / mass, (images.sum(1) @ grid) / mass


def test_decalage_borne_en_pixels():
    torch.manual_seed(0)
    x = torch.zeros(500, 28, 28)
    x[:, 12:16, 12:16] = 1
    rows, cols = positions(T.random_deformation(x.flatten(1), decalage=2.0))
    for position in (rows, cols):
        gap = (position - 13.5).abs()
        assert gap.max() <= 2 + 1e-3 and gap.max() > 1.5   # jusqu'à 2 pixels, et toute la plage sert


def test_rotation_bornee():
    torch.manual_seed(0)
    x = torch.zeros(500, 28, 28)
    x[:, 12:16, 20:24] = 1                                  # carré à droite du centre
    rows, cols = positions(T.random_deformation(x.flatten(1), rotation=15.0))
    angles = torch.rad2deg(torch.atan2(rows - 13.5, cols - 13.5)).abs()
    assert angles.max() <= 15.5 and angles.max() > 12
    assert torch.hypot(rows - 13.5, cols - 13.5).sub(8).abs().max() < 0.2


def test_tirage_propre_a_chaque_image():
    x = torch.rand(1, 784).repeat(2, 1)
    out = T.random_deformation(x, **AMPLITUDES)
    assert not torch.allclose(out[0], out[1])


# --------------------------------------------------------------------------- #
# Entraînement
# --------------------------------------------------------------------------- #
def test_entrainement_reproductible_et_modifie(data_fold0):
    def run(**options):
        return T.train_run(data_fold0, "baseline", seed=0, **FAST, **options)[0]

    deformed = run(deformations=AMPLITUDES)
    assert same_weights(deformed, run(deformations=AMPLITUDES))
    assert not same_weights(deformed, run())


@pytest.mark.parametrize("schedule", ["linear", "random"])
def test_reprise_exacte(data_fold0, tmp_path, monkeypatch, schedule):
    options = dict(FAST, deformations=AMPLITUDES, lr_schedule=schedule, optimizer="radam")
    reference, _ = T.train_run(data_fold0, "baseline", seed=0, **options)
    save, path = T.save_checkpoint, tmp_path / "point.pt"

    def interrupted(target, state):
        save(target, state)
        if state["step"] == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(T, "save_checkpoint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        T.train_run(data_fold0, "baseline", seed=0, checkpoint_path=path, checkpoint_every=3, **options)
    monkeypatch.setattr(T, "save_checkpoint", save)
    resumed, _ = T.train_run(data_fold0, "baseline", seed=0, checkpoint_path=path, checkpoint_every=3, **options)
    assert same_weights(reference, resumed)


def test_point_de_reprise_sans_deformations_inchange(data_fold0, tmp_path):
    plain, deformed = tmp_path / "sans.pt", tmp_path / "avec.pt"
    T.train_run(data_fold0, "baseline", seed=0, checkpoint_path=plain, **FAST)
    T.train_run(data_fold0, "baseline", seed=0, checkpoint_path=deformed, deformations=AMPLITUDES, **FAST)
    assert "deformations" not in torch.load(plain, weights_only=True)["config"]
    assert torch.load(deformed, weights_only=True)["config"]["deformations"] == AMPLITUDES
    with pytest.raises(ValueError):  # les deux entraînements ne se mélangent pas
        T.train_run(data_fold0, "baseline", seed=0, checkpoint_path=plain, deformations=AMPLITUDES, **FAST)


def test_refuse_hors_baseline(data_fold0):
    with pytest.raises(ValueError, match="baseline"):
        T.train_run(data_fold0, "vat", seed=0, eps=2.0, deformations=AMPLITUDES, **FAST)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def write(tmp_path, cfg):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def test_config_valide_et_dossiers_a_part():
    cfg = load_config(CONFIG)
    sup = load_config(ROOT / "configs" / "sup_mlp.yaml")
    for stage in ("train", "hpo", "nested"):
        assert train_settings(cfg, stage)["deformations"] == AMPLITUDES
        assert "deformations" not in train_settings(sup, stage)
    assert not set(cfg["paths"].values()) & set(sup["paths"].values())
    assert cfg["model"]["layer_sizes"] == sup["model"]["layer_sizes"]


@pytest.mark.parametrize("change", [
    {"rotation": -1.0}, {"zoom": 1.0}, {"decalage": "2"}, {"inconnue": 1.0}])
def test_amplitudes_invalides_refusees(tmp_path, change):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["train"]["deformations"].update(change)
    with pytest.raises(ValueError, match="deformations"):
        load_config(write(tmp_path, cfg))


def test_config_vat_avec_deformations_refusee(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "vat_mlp.yaml").read_text(encoding="utf-8"))
    cfg["train"]["deformations"] = copy.deepcopy(AMPLITUDES)
    with pytest.raises(ValueError, match="deformations"):
        load_config(write(tmp_path, cfg))


@pytest.mark.parametrize("grid, valid", [([0.0, 0.5], True), ([1.0], False), ([-0.1], False)])
def test_recherche_du_dropout(tmp_path, grid, valid):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["hpo"]["etapes"] = [{"dropout": grid}]
    if valid:
        assert load_config(write(tmp_path, cfg))["hpo"]["etapes"] == [{"dropout": grid}]
    else:
        with pytest.raises(ValueError, match="dropout"):
            load_config(write(tmp_path, cfg))
