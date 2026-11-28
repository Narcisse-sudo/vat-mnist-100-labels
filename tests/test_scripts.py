"""Tests des scripts : reprise de la grille de ε (scripts/hpo.py) et choix de ε
pour l'entraînement final (scripts/train.py).

"""

import importlib.util
from pathlib import Path

import optuna
import pytest

from vat_mnist.utils import load_config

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
