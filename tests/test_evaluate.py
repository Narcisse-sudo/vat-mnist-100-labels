"""Tests de evaluate.py (evaluate, test_model) et de utils.py (setup_logging).
"""

import logging
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import vat_mnist.evaluate as E
import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.evaluate import evaluate
from vat_mnist.models import MLP
from vat_mnist.utils import setup_logging

FAST = dict(n_updates=10, eval_every=10, log_every=5, batch_size_ul=32)


# --------------------------------------------------------------------------- #
# evaluate
# --------------------------------------------------------------------------- #
def test_evaluate_paquets_et_mode():
    torch.manual_seed(0)
    model = MLP().train()
    x, y = torch.rand(250, 784), torch.randint(0, 10, (250,))
    a = evaluate(model, x, y)
    b = evaluate(model, x, y, batch_size=7)                 
    assert a["err"] == b["err"] and a["ce"] == pytest.approx(b["ce"], rel=1e-5)
    assert 0 <= a["err"] <= 1 and a["ce"] > 0
    assert model.training                                     
    model.eval()
    evaluate(model, x, y)
    assert not model.training                                 

def test_evaluate_sans_bruit():
    model = MLP().train()                                    
    x, y = torch.rand(64, 784), torch.randint(0, 10, (64,))
    assert evaluate(model, x, y) == evaluate(model, x, y)     


def test_evaluate_erreur_connue():
    model = MLP()
    with torch.no_grad():                                     
        model.out.weight.zero_()
        model.out.bias.copy_(torch.arange(10) == 3)
    y = torch.tensor([3, 3, 3, 1])
    assert evaluate(model, torch.rand(4, 784), y)["err"] == pytest.approx(0.25)


# --------------------------------------------------------------------------- #
# test_model
# --------------------------------------------------------------------------- #
def test_test_model_identique_au_modele_en_memoire(tmp_path):
    ckpt = tmp_path / "vat.pt"
    model, _ = T.train_run(D.load_data(seed=0), "vat", seed=0, eps=2.0, checkpoint_path=ckpt, **FAST)
    result = E.test_model(ckpt)
    assert result["method"] == "vat" and result["eps"] == 2.0 and result["seed"] == 0
    d = D.load_data(seed=0, include_test=True)
    assert len(d["x_test"]) == 10_000
    in_memory = evaluate(model, d["x_test"], d["y_test"])
    assert result["test_err"] == in_memory["err"]            
    assert result["test_ce"] == pytest.approx(in_memory["ce"], rel=1e-6)


def test_test_model_refuse_un_entrainement_non_termine(tmp_path, monkeypatch):
    ckpt = tmp_path / "non_fini.pt"
    original = T.save_checkpoint

    def coupe(path, state):
        original(path, state)
        raise KeyboardInterrupt("coupure simulée")

    monkeypatch.setattr(T, "save_checkpoint", coupe)
    with pytest.raises(KeyboardInterrupt):
        T.train_run(D.load_data(seed=0), "baseline", seed=0, n_updates=20, checkpoint_every=5,
                    batch_size_ul=32, checkpoint_path=ckpt)
    with pytest.raises(ValueError, match="non terminé"):
        E.test_model(ckpt)


def test_test_model_courbe_de_test_et_fichiers(tmp_path):
    ckpt, log_dir = tmp_path / "vat.pt", tmp_path / "tb"
    T.train_run(D.load_data(seed=0), "vat", seed=0, eps=2.0, checkpoint_path=ckpt, log_dir=log_dir,
                snapshot_every=5, n_updates=15, eval_every=5, log_every=5, batch_size_ul=32)
    result = E.test_model(ckpt, log_dir=log_dir, out_dir=tmp_path / "probs", figures_dir=tmp_path / "fig")
    assert [p["step"] for p in result["test_curve"]] == [5, 10, 15]  
    assert result["test_curve"][-1]["err"] == result["test_err"]
    assert [p["step"] for p in result["train_curve"]] == [5, 10, 15]
    assert result["test_acc"] == pytest.approx(1 - result["test_err"])
    assert sum(map(sum, result["metrics"]["confusion_matrix"])) == 10_000
    for key in ("probs", "matrice_confusion", "precision_rappel", "courbes", "erreurs_test", "perturbations"):
        assert Path(result["files"][key]).exists()

    # Courbe de test ajoutée au dossier TensorBoard de l'entraînement, sans doublon si on relance.
    E.test_model(ckpt, log_dir=log_dir)
    assert len(list(log_dir.glob("*.test"))) == 1
    ea = EventAccumulator(str(log_dir))
    ea.Reload()
    assert {"erreur/test", "exactitude/test", "ce/test", "erreur/train"} <= set(ea.Tags()["scalars"])
    assert [s.step for s in ea.Scalars("erreur/test")] == [5, 10, 15]
    assert "test/matrice_confusion" in ea.Tags()["images"]


def test_classification_metrics_valeurs_connues():
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9])
    pred = torch.tensor([0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9])  
    probs = torch.nn.functional.one_hot(pred, 10).float()
    m = E.classification_metrics(y, probs)
    assert m["err"] == pytest.approx(1 / 13) and m["acc"] == pytest.approx(12 / 13)
    assert m["confusion_matrix"][0][1] == 1 and m["confusion_matrix"][0][0] == 1
    assert m["per_class"]["recall"][0] == pytest.approx(0.5)      
    assert m["per_class"]["precision"][1] == pytest.approx(2 / 3) 
    assert m["per_class"]["f1"][9] == pytest.approx(1.0)
    assert 0 < m["f1_macro"] < 1


def test_predict_proba():
    model = MLP().train()
    p = E.predict_proba(model, torch.rand(37, 784), batch_size=10)
    assert p.shape == (37, 10) and torch.allclose(p.sum(1), torch.ones(37))
    assert model.training                                    


# --------------------------------------------------------------------------- #
# setup_logging
# --------------------------------------------------------------------------- #
def test_setup_logging_niveau_et_fichier(tmp_path):
    log_file = tmp_path / "logs" / "run.log"                  
    logger = logging.getLogger("vat_mnist.essai")
    try:
        setup_logging("INFO", log_file)
        logger.debug("message debug")
        logger.info("message info")
        setup_logging("DEBUG", log_file)                      
        logger.debug("message debug 2")
    finally:
        setup_logging("WARNING")                              
    text = log_file.read_text(encoding="utf-8")
    assert "[INFO] message info" in text
    assert "message debug 2" in text                          
    assert "message debug\n" not in text                    
