"""Tests du dropout spatial du CNN, des configs de régularisation de sup_cnn et des configs courtes de rpt."""

import copy
from pathlib import Path

import pytest
import torch
import yaml

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.models import CNN, build_model
from vat_mnist.utils import experiment_name, load_config, train_settings

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
REG = CONFIGS / "regularisation"
FAST = dict(n_updates=6, eval_every=3, log_every=3, batch_size_l=32, batch_size_ul=32)


def write(tmp_path, cfg):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Réseau
# --------------------------------------------------------------------------- #
def test_sans_dropout2d_meme_reseau_qu_avant():
    """À 0 (ou absent), aucune couche n'est ajoutée : les anciens points de reprise se rechargent."""
    old, zero = CNN(noise_std=0.5), CNN(noise_std=0.5, dropout2d=0.0)
    assert [type(m) for m in old.features] == [type(m) for m in zero.features]
    assert not any(isinstance(m, torch.nn.Dropout2d) for m in old.features)
    assert list(old.state_dict()) == list(zero.state_dict())


def test_dropout2d_une_couche_par_bloc_sans_poids():
    base, reg = CNN(), CNN(dropout2d=0.1)
    layers = [m for m in reg.features if isinstance(m, torch.nn.Dropout2d)]
    assert len(layers) == 3 and all(m.p == 0.1 for m in layers)
    # mêmes poids (les indices des couches se décalent, mais pas les formes) : seul l'apprentissage change
    assert [v.shape for v in base.state_dict().values()] == [v.shape for v in reg.state_dict().values()]


def test_dropout2d_actif_seulement_a_l_apprentissage():
    model = CNN(dropout2d=0.5)
    x = torch.rand(4, 1, 28, 28)
    model.eval()
    assert torch.equal(model(x), model(x))
    model.train()
    torch.manual_seed(0)
    assert not torch.equal(model(x), model(x))


def test_build_model_passe_dropout2d():
    model = build_model(name="cnn", channels=[32, 64, 128], hidden_size=256,
                        noise_std=0.0, dropout=0.5, dropout2d=0.2)
    assert any(isinstance(m, torch.nn.Dropout2d) and m.p == 0.2 for m in model.features)


# --------------------------------------------------------------------------- #
# Configs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", [p.stem for p in sorted(REG.glob("sup_cnn_*.yaml"))])
def test_configs_sup_cnn_regularisees(name):
    cfg, sup = load_config(REG / f"{name}.yaml"), load_config(CONFIGS / "sup_cnn.yaml")
    assert cfg["method"]["name"] == "baseline" and cfg["model"]["name"] == "cnn"
    # réglages de départ : ceux retenus pour sup_cnn
    assert cfg["model"]["noise_std"] == 0.0
    assert (cfg["train"]["lr"], cfg["train"]["lr_schedule"], cfg["train"]["warmup_epochs"],
            cfg["train"]["optimizer"]) == (0.003, "random", 5, "adam")
    assert cfg["train"]["n_updates"] == cfg["hpo"]["n_updates"] == 67878
    assert not set(cfg["paths"].values()) & set(sup["paths"].values())  # rien d'écrasé


def test_chemins_distincts_entre_configs_sup_cnn():
    paths = [tuple(load_config(p)["paths"].values()) for p in sorted(REG.glob("sup_cnn_*.yaml"))]
    flat = [v for p in paths for v in p]
    assert len(flat) == len(set(flat))


def test_decalage_trois_forces_croissantes():
    amplitudes = {n: load_config(REG / f"sup_cnn_decalage_{n}.yaml")["train"]["deformations"]
                  for n in ("faible", "moyen", "fort")}
    assert [(a["decalage"], a["rotation"]) for a in amplitudes.values()] == [(1.0, 5.0), (2.0, 10.0), (3.0, 15.0)]
    assert all(a["zoom"] == 0 and a["inclinaison"] == 0 for a in amplitudes.values())


def test_dropout2d_phases():
    assert load_config(REG / "sup_cnn_dropout2d_phase1.yaml")["hpo"]["etapes"] == [{"dropout2d": [0.1]}]
    assert load_config(REG / "sup_cnn_dropout2d_phase2.yaml")["hpo"]["etapes"] == [{"dropout2d": [0.05, 0.1, 0.2]}]


@pytest.mark.parametrize("name", ["vat_cnn", "vatent_cnn", "rpt_cnn"])
def test_dropout2d_refuse_hors_baseline(tmp_path, name):
    cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    cfg["model"]["dropout2d"] = 0.1
    with pytest.raises(ValueError, match="dropout2d"):
        load_config(write(tmp_path, cfg))


def test_dropout2d_refuse_pour_le_mlp(tmp_path):
    cfg = yaml.safe_load((CONFIGS / "sup_mlp.yaml").read_text(encoding="utf-8"))
    cfg["model"]["dropout2d"] = 0.1
    with pytest.raises(ValueError, match="dropout2d"):
        load_config(write(tmp_path, cfg))


def test_config_sans_dropout2d_signature_inchangee():
    cfg = load_config(CONFIGS / "sup_cnn.yaml")
    assert "dropout2d" not in train_settings(cfg)["model_config"]


@pytest.mark.parametrize("grid", [[1.0], [-0.1]])
def test_recherche_dropout2d_valeurs_invalides(tmp_path, grid):
    cfg = yaml.safe_load((REG / "sup_cnn_dropout2d_phase2.yaml").read_text(encoding="utf-8"))
    cfg["hpo"]["etapes"] = [{"dropout2d": grid}]
    with pytest.raises(ValueError, match="dropout2d"):
        load_config(write(tmp_path, cfg))


def test_entrainement_court_avec_dropout2d():
    data = D.load_data(seed=0, fold=0, flatten=False)
    model, _ = T.train_run(data, "baseline", seed=0,
                           model_config={"name": "cnn", "channels": [32, 64, 128], "hidden_size": 256,
                                         "noise_std": 0.0, "dropout": 0.5, "dropout2d": 0.1}, **FAST)
    assert any(isinstance(m, torch.nn.Dropout2d) for m in model.features)


# --------------------------------------------------------------------------- #
# Versions courtes de rpt
# --------------------------------------------------------------------------- #
def test_rpt_mlp_iter_valeurs_lues_sur_les_courbes():
    cfg, long = load_config(CONFIGS / "rpt_mlp_iter.yaml"), load_config(CONFIGS / "rpt_mlp.yaml")
    assert (cfg["train"]["eps"], cfg["train"]["n_updates"], cfg["train"]["decay_start"]) == (5.0, 7000, 6999)
    assert cfg["method"]["alpha"] == 0.5 and cfg["method"]["xi"] == 0.01
    assert (cfg["train"]["lr"], cfg["train"]["optimizer"], cfg["train"]["lr_schedule"]) == (0.002, "adam", "linear")
    assert cfg["model"] == long["model"] and cfg["model"]["noise_std"] == 0.5
    assert not set(cfg["paths"].values()) & set(long["paths"].values())


def test_rpt_cnn_large_dossiers_a_part():
    cfg, main = load_config(CONFIGS / "rpt_cnn_large.yaml"), load_config(CONFIGS / "rpt_cnn.yaml")
    assert cfg["hpo"]["etapes"] == [{"eps": [12.0, 16.0, 20.0]}]
    assert not set(cfg["paths"].values()) & set(main["paths"].values())
    cfg["hpo"]["etapes"], cfg["paths"] = main["hpo"]["etapes"], main["paths"]
    cfg["method"]  # le reste est identique à rpt_cnn
    assert cfg == main


# --------------------------------------------------------------------------- #
# Protocole : aucune régularisation ajoutée à vat, vatent et rpt
# --------------------------------------------------------------------------- #
SEMI_CONFIGS = [f"{m}_{n}" for m in ("vat", "vatent", "rpt") for n in ("mlp", "cnn")] + ["rpt_cnn_large", "rpt_mlp_iter"]
REGULARISATIONS = {"dropout", "dropout2d"}


@pytest.mark.parametrize("name", SEMI_CONFIGS)
def test_vat_vatent_rpt_ne_cherchent_aucune_regularisation(name):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    searched = {key for stage in cfg["hpo"]["etapes"] for key in stage}
    assert not searched & REGULARISATIONS
    assert "dropout2d" not in cfg["model"] and "deformations" not in cfg["train"] and "experience" not in cfg


# --------------------------------------------------------------------------- #
# Clé facultative experience (nom de la variante)
# --------------------------------------------------------------------------- #
def test_noms_des_variantes():
    assert experiment_name(load_config(CONFIGS / "sup_cnn.yaml")) == "sup_cnn"   # sans la clé : inchangé
    for name, expected in [("sup_cnn_dropout2d_phase1", "sup_cnn_dropout2d"), ("sup_cnn_dropout2d_phase2", "sup_cnn_dropout2d"),
                           ("sup_cnn_decalage_faible", "sup_cnn_decalage"), ("sup_cnn_decalage_fort", "sup_cnn_decalage")]:
        assert experiment_name(load_config(REG / f"{name}.yaml")) == expected


@pytest.mark.parametrize("name", ["vat_cnn", "vatent_mlp", "rpt_cnn"])
def test_experience_refusee_hors_baseline(tmp_path, name):
    cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    cfg["experience"] = "variante"
    with pytest.raises(ValueError, match="experience"):
        load_config(write(tmp_path, cfg))


@pytest.mark.parametrize("value", ["", "a/b", "deux mots", 3, None])
def test_experience_invalide_refusee(tmp_path, value):
    cfg = yaml.safe_load((CONFIGS / "sup_cnn.yaml").read_text(encoding="utf-8"))
    cfg["experience"] = value
    with pytest.raises(ValueError, match="experience"):
        load_config(write(tmp_path, cfg))


def test_decalage_agit_sur_le_cnn():
    """Avec le CNN (images 1 x 28 x 28), les déformations changent l'entraînement, et elles sont reproductibles."""
    data = D.load_data(seed=0, fold=0, flatten=False)
    cnn = {"name": "cnn", "channels": [32, 64, 128], "hidden_size": 256, "noise_std": 0.0, "dropout": 0.5}
    options = dict(model_config=cnn, lr=0.01, **FAST)
    amplitudes = {"rotation": 10.0, "zoom": 0.0, "inclinaison": 0.0, "decalage": 2.0}
    plain, _ = T.train_run(data, "baseline", seed=0, **options)
    deformed, _ = T.train_run(data, "baseline", seed=0, deformations=amplitudes, **options)
    again, _ = T.train_run(data, "baseline", seed=0, deformations=amplitudes, **options)
    same = lambda a, b: all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    assert not same(plain, deformed) and same(deformed, again)
