"""Tests des scripts : reprise de la grille de ε (scripts/hpo.py) et choix de ε
pour l'entraînement final (scripts/train.py).

"""

import importlib.util
import json
from pathlib import Path

import optuna
import pytest

from vat_mnist.utils import experiment_name, load_config

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_script(name):
    """Charge scripts/<name>.py comme un module (nommé script_<name>)."""
    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hpo = load_script("hpo")
train_script = load_script("train")
State = optuna.trial.TrialState
# Grille de ε de la config vat (la même que dans les configs rpt et vat_entmin).
GRID = load_config(Path(__file__).resolve().parents[1] / "configs" / "vat.yaml")["hpo"]["eps_grid"]


def new_study(tmp_path, name="vat_seed0"):
    return optuna.create_study(study_name=name, storage=f"sqlite:///{tmp_path / 'optuna.db'}",
                               direction="minimize")


def run_queued(study, value=1.0):
    """Exécute tous les essais en file d'attente, avec une valeur fixe."""
    while any(t.state == State.WAITING for t in study.trials):
        trial = study.ask()
        trial.suggest_categorical("eps", GRID)
        study.tell(trial, value)


# --------------------------------------------------------------------------- #
# queue_missing_eps (scripts/hpo.py)
# --------------------------------------------------------------------------- #
def test_queue_nouvelle_etude(tmp_path):
    study = new_study(tmp_path)
    assert hpo.queue_missing_eps(study, GRID) == len(GRID)
    queued = [t.system_attrs["fixed_params"]["eps"] for t in study.trials]
    assert sorted(queued) == sorted(GRID)            


def test_queue_reprise_apres_coupure(tmp_path):
    study = new_study(tmp_path)
   
    study.enqueue_trial({"eps": 0.5})
    t = study.ask()
    t.suggest_categorical("eps", GRID)
    study.tell(t, 0.8)
    study.enqueue_trial({"eps": 1.0})
    t = study.ask()
    t.suggest_categorical("eps", GRID)              
    study.enqueue_trial({"eps": 2.0})                         

    n_todo = hpo.queue_missing_eps(study, GRID)
    assert n_todo == len(GRID) - 1                    
    states = {t.number: t.state for t in study.trials}
    assert states[1] == State.FAIL                            
    waiting = [t.system_attrs["fixed_params"]["eps"] for t in study.trials if t.state == State.WAITING]
    assert sorted(waiting) == sorted(e for e in GRID if e != 0.5)  

    # Une seconde reprise avant d'avoir rien lancé n'ajoute rien.
    assert hpo.queue_missing_eps(study, GRID) == n_todo
    assert len(study.trials) == 3 + (n_todo - 1)


def test_queue_grille_finie(tmp_path):
    study = new_study(tmp_path)
    hpo.queue_missing_eps(study, GRID)
    run_queued(study)
    n_trials = len(study.trials)
    assert hpo.queue_missing_eps(study, GRID) == 0                  
    assert len(study.trials) == n_trials                    


# --------------------------------------------------------------------------- #
# choose_eps (scripts/train.py)
# --------------------------------------------------------------------------- #
def test_choose_eps(tmp_path):
    storage = f"sqlite:///{tmp_path / 'optuna.db'}"
    assert train_script.choose_eps("baseline", 2.0, storage, 0) is None  
    assert train_script.choose_eps("vat", 2.0, storage, 0) == 2.0         
    with pytest.raises(ValueError, match="lancez d'abord scripts/hpo.py"):
        train_script.choose_eps("vat", None, storage, 0)               
    study = new_study(tmp_path)
    for eps, value in [(1.0, 0.9), (3.0, 0.4), (5.0, 0.6)]:
        study.enqueue_trial({"eps": eps})
        t = study.ask()
        t.suggest_categorical("eps", GRID)
        study.tell(t, value)
    assert train_script.choose_eps("vat", None, storage, 0) == 3.0        
    with pytest.raises(ValueError):
        train_script.choose_eps("vat", None, storage, 1)
    # Une expérience CNN ne relit jamais l'étude du MLP.
    assert train_script.choose_eps("vat", None, storage, 0, "vat") == 3.0
    with pytest.raises(ValueError, match="vat_cnn_seed0"):
        train_script.choose_eps("vat", None, storage, 0, "vat_cnn")
    # Une étude faite sans montée du poids de la LDS ne sert pas à un entraînement avec montée.
    with pytest.raises(ValueError, match="alpha_rampup"):
        train_script.choose_eps("vat", None, storage, 0, "vat", alpha_rampup=1500)
    study.set_user_attr("alpha_rampup", 1500)
    assert train_script.choose_eps("vat", None, storage, 0, "vat", alpha_rampup=1500) == 3.0


def test_nom_experience():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "vat.yaml")
    assert experiment_name(cfg) == "vat"
    cfg["model"]["name"] = "cnn"
    assert experiment_name(cfg) == "vat_cnn"


# --------------------------------------------------------------------------- #
# save_validation_curves (scripts/hpo.py)
# --------------------------------------------------------------------------- #
def test_courbes_de_validation(tmp_path):
    study = new_study(tmp_path)
    assert hpo.save_validation_curves(study, tmp_path / "vide.png") is None
    for eps in (1.0, 2.0):
        study.enqueue_trial({"eps": eps})
        t = study.ask()
        t.suggest_categorical("eps", GRID)
        t.set_user_attr("curves", [[{"step": 10, "err": 0.1, "ce": 0.3}, {"step": 20, "err": 0.05, "ce": 0.2}]])
        study.tell(t, 0.2)
    path = hpo.save_validation_curves(study, tmp_path / "fig" / "courbes.png")
    assert path.exists()


# --------------------------------------------------------------------------- #
# Validation croisée imbriquée (scripts/nested.py)
# --------------------------------------------------------------------------- #
nested = load_script("nested")


def test_nested_choose_eps():
    assert nested.choose_eps({1.0: [0.5, 0.7], 2.0: [0.2, 0.3], 5.0: [0.3, 0.3]}) == 2.0
    assert nested.choose_eps({1.0: [0.3], 2.0: [0.3]}) == 1.0  # égalité : premier de la grille


@pytest.mark.parametrize("method", ["baseline", "vat"])
def test_nested_deroulement_et_reprise(method, tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / f"{method}.yaml")
    grid = cfg["nested"]["eps_grid"] or []
    calls = []

    def ce_of(eps):
        return 0.1 if eps in (None, 2.0) else 0.5             # ε = 2 meilleur sur les blocs internes

    def fake_train_run(data, method, seed, eps, **kwargs):
        # Fuite interdite : le bloc de validation n'est ni appris ni dans le lot non labellisé.
        val = set(data["idx_val"].tolist())
        assert not val & set(data["idx_l"].tolist()) and not val & set(data["idx_ul"].tolist())
        assert kwargs["batch_size_l"] <= len(data["y_l"])
        calls.append((len(data["y_l"]), eps))
        return eps, [{"step": kwargs["n_updates"], "ce": ce_of(eps), "err": 0.05}]

    def fake_evaluate(model, x, y):
        # Le réseau (ici son ε) est mesuré sur l'autre bloc, absent de son apprentissage.
        assert len(y) == 20
        return {"ce": ce_of(model), "err": 0.05}

    monkeypatch.setattr(nested, "train_run", fake_train_run)
    monkeypatch.setattr(nested, "evaluate", fake_evaluate)
    path = tmp_path / "imbriquee.json"
    summary = nested.NestedCV(cfg, path).run()

    # Un apprentissage par paire de blocs internes et par ε : 10 au lieu de 20.
    n_inner = 10 * len(grid)
    assert len(calls) == n_inner + 5
    assert sum(n == 60 for n, _ in calls) == n_inner and sum(n == 80 for n, _ in calls) == 5
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    assert len(runs) == 20 * len(grid) + 5
    assert sum("reseau_de" in r for r in runs.values()) == n_inner
    assert [o["eps"] for o in summary["outer"]] == [2.0 if grid else None] * 5
    assert summary["err_mean"] == pytest.approx(0.05)

    # Reprise : rien n'est refait.
    calls.clear()
    assert nested.NestedCV(cfg, path).run() == summary
    assert calls == []

    # Autre recherche (autre nombre de pas) : le fichier est refusé.
    cfg["nested"]["n_updates"] += 1
    with pytest.raises(ValueError, match="autre recherche"):
        nested.NestedCV(cfg, path)
