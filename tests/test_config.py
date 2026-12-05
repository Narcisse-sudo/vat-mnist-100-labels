"""Tests des configs (configs/*.yaml) et de leur lecture (load_config, train_settings)."""

import copy
from pathlib import Path

import pytest
import yaml

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.utils import load_config, train_settings

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
METHODS = ["baseline", "rpt", "vat", "vat_entmin"]
NAMES = {"baseline": "sup_mlp", "rpt": "rpt_mlp", "vat": "vat_mlp", "vat_entmin": "vatent_mlp"}


def write(tmp_path, cfg):
    """Écrit une config modifiée dans un fichier temporaire et renvoie son chemin."""
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def raw(method):
    return yaml.safe_load((CONFIGS / f"{NAMES[method]}.yaml").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Les quatre configs du projet
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", METHODS)
def test_configs_du_projet_valides(method):
    cfg = load_config(CONFIGS / f"{NAMES[method]}.yaml")
    assert cfg["method"]["name"] == method                    # un fichier par méthode
    assert ("eps" in cfg["hpo"]["etapes"][0]) == (method != "baseline")  # ε d'abord, sauf baseline
    for stage in ["train", "nested", "hpo"]:
        settings = train_settings(cfg, stage)
        assert set(settings) <= set(T._train_run.__code__.co_varnames)  # arguments de train_run


def test_configs_coherentes_entre_methodes():
    cfgs = {m: load_config(CONFIGS / f"{NAMES[m]}.yaml") for m in METHODS}
    # Même modèle et mêmes réglages d'entraînement : seule la méthode change.
    for m in METHODS[1:]:
        assert cfgs[m]["model"] == cfgs["baseline"]["model"]
        assert cfgs[m]["train"] == cfgs["baseline"]["train"]
        assert cfgs[m]["paths"] == cfgs["baseline"]["paths"]
    # RPT et VAT + entropie : mêmes réglages communs (repris de VAT), seul ε est cherché.
    assert cfgs["rpt"]["hpo"] == cfgs["vat_entmin"]["hpo"]
    assert {k: v for k, v in cfgs["rpt"]["hpo"].items() if k not in ("reprend", "etapes")} \
        == {k: v for k, v in cfgs["vat"]["hpo"].items() if k not in ("reprend", "etapes")}
    assert cfgs["rpt"]["nested"] == cfgs["vat"]["nested"] == cfgs["vat_entmin"]["nested"]
    assert {k: v for k, v in cfgs["baseline"]["nested"].items() if k != "eps_grid"} \
        == {k: v for k, v in cfgs["vat"]["nested"].items() if k != "eps_grid"}


def test_train_settings_nested():
    cfg = load_config(CONFIGS / "vat_mlp.yaml")
    final, nested = train_settings(cfg, "train"), train_settings(cfg, "nested")
    assert nested["n_updates"] == cfg["nested"]["n_updates"]
    assert nested["eval_every"] == cfg["nested"]["eval_every"]
    assert nested["image_every"] is None
    assert nested["lr"] == final["lr"] and nested["model_config"] == final["model_config"]
    assert final["model_config"] == cfg["model"]              # section model passée entière


def test_train_settings_hpo_remplace_les_pas():
    cfg = load_config(CONFIGS / "vat_mlp.yaml")
    final, search = train_settings(cfg, "train"), train_settings(cfg, "hpo")
    assert final["n_updates"] == cfg["train"]["n_updates"]
    assert search["n_updates"] == cfg["hpo"]["n_updates"]
    assert search["eval_every"] == cfg["hpo"]["eval_every"]
    assert search["image_every"] == cfg["hpo"]["image_every"]
    stage_keys = ("n_updates", "decay_start", "eval_every", "image_every")
    assert {k: v for k, v in search.items() if k not in stage_keys} \
        == {k: v for k, v in final.items() if k not in stage_keys}
    with pytest.raises(ValueError):
        train_settings(cfg, "final")


# --------------------------------------------------------------------------- #
# Erreurs détectées au chargement
# --------------------------------------------------------------------------- #
def test_cle_inconnue_refusee(tmp_path):
    cfg = raw("vat")
    cfg["train"]["learning_rate"] = 0.01                      # faute de frappe (au lieu de lr)
    with pytest.raises(ValueError, match="clés inconnues"):
        load_config(write(tmp_path, cfg))


def test_cle_manquante_refusee(tmp_path):
    cfg = raw("vat")
    del cfg["hpo"]["etapes"]
    with pytest.raises(ValueError, match="clés manquantes"):
        load_config(write(tmp_path, cfg))


def test_methode_inconnue_refusee(tmp_path):
    cfg = raw("vat")
    cfg["method"]["name"] = "vatt"
    with pytest.raises(ValueError, match="method.name"):
        load_config(write(tmp_path, cfg))


def test_decoupage_des_donnees_verifie(tmp_path):
    cfg = raw("vat")
    cfg["data"]["n_labeled"] = 1000                           # contredit configs/splits.json
    with pytest.raises(ValueError, match="découpage figé"):
        load_config(write(tmp_path, cfg))


def test_regles_par_methode(tmp_path):
    base = raw("baseline")
    with_eps = copy.deepcopy(base)
    with_eps["train"]["eps"] = 2.0
    with pytest.raises(ValueError, match="pas de ε"):         # baseline sans ε
        load_config(write(tmp_path, with_eps))
    with_hpo = copy.deepcopy(base)
    with_hpo["hpo"] = raw("vat")["hpo"]
    with pytest.raises(ValueError, match="ne se cherche pas|reprend"):  # baseline sans ε à chercher
        load_config(write(tmp_path, with_hpo))
    with_grid = copy.deepcopy(base)
    with_grid["nested"]["eps_grid"] = [1.0]
    with pytest.raises(ValueError, match="nested.eps_grid"):  # baseline sans grille de ε
        load_config(write(tmp_path, with_grid))
    no_grid = raw("vat")
    no_grid["nested"]["eps_grid"] = None
    with pytest.raises(ValueError, match="nested.eps_grid"):  # méthode semi-supervisée : grille obligatoire
        load_config(write(tmp_path, no_grid))
    vat = raw("vat")
    vat["method"]["entmin_weight"] = 1.0
    with pytest.raises(ValueError, match="clés inconnues"):   # entropie réservée à vat_entmin
        load_config(write(tmp_path, vat))


# --------------------------------------------------------------------------- #
# Les réglages de la config sont bien appliqués
# --------------------------------------------------------------------------- #
def test_layer_sizes_et_entmin_weight_appliques(tmp_path):
    cfg = raw("vat_entmin")
    cfg["model"]["layer_sizes"] = [784, 64, 10]               # petit réseau
    cfg["method"]["entmin_weight"] = 0.0                      # entropie sans effet
    cfg = load_config(write(tmp_path, cfg))
    settings = train_settings(cfg)
    settings.update(n_updates=5, eval_every=5, log_every=5, batch_size_ul=16)
    model, _ = T.train_run(D.load_data(seed=0), "vat_entmin", seed=0, eps=1.0, **settings)
    assert [m.out_features for m in model.modules() if hasattr(m, "out_features")] == [64, 10]

    x = D.load_data(seed=0)["x_l"][:16]
    y = D.load_data(seed=0)["y_l"][:16]
    loss, logs = T.compute_loss(model, x, y, x, "vat_entmin", eps=1.0, entmin_weight=0.0)
    assert loss.item() == pytest.approx(logs["ce"] + logs["lds"], rel=1e-5)  # poids 0 : pas d'entropie
