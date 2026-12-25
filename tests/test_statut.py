"""Tests du statut en direct (vat_mnist.statut) : écriture par machine, état
« interrompu ? », tableau, recopie dans la feuille de route, et écriture par
train_run pendant un vrai petit entraînement."""

import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import torch

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist import statut as S
from vat_mnist.utils import load_config

ROOT = Path(__file__).resolve().parents[1]

FAST = dict(n_updates=20, eval_every=10, log_every=5, batch_size_ul=32)


@pytest.fixture(autouse=True)
def machine(monkeypatch):
    monkeypatch.setenv("VAT_MACHINE", "pc-essai")


def test_un_fichier_par_machine_et_mise_a_jour(tmp_path, monkeypatch):
    S.write_status(tmp_path, "vat_eps1_seed0", etat="en cours", pas=0)
    S.write_status(tmp_path, "vat_eps1_seed0", pas=10)            # garde les autres champs
    monkeypatch.setenv("VAT_MACHINE", "colab-ousmane")
    S.write_status(tmp_path, "vat_eps2_seed0", etat="fini")
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["colab-ousmane.json", "pc-essai.json"]
    runs = json.loads((tmp_path / "pc-essai.json").read_text(encoding="utf-8"))
    assert runs["vat_eps1_seed0"]["etat"] == "en cours" and runs["vat_eps1_seed0"]["pas"] == 10
    assert {e["nom"] for e in S.read_all(tmp_path)} == {"vat_eps1_seed0", "vat_eps2_seed0"}


def test_sans_dossier_rien_n_est_ecrit(tmp_path):
    S.RunStatus(None, "x").update(etat="en cours")
    S.RunStatus(tmp_path, None).update(etat="en cours")
    assert list(tmp_path.iterdir()) == []


def test_en_cours_sans_nouvelle_devient_interrompu():
    t = datetime.now().astimezone()
    entry = {"etat": "en cours", "mise_a_jour": t.isoformat(timespec="seconds")}
    assert S.state(entry, at=t + timedelta(minutes=30)) == "en cours"
    assert S.state(entry, at=t + timedelta(hours=3)) == "interrompu ?"
    assert S.state({**entry, "etat": "fini"}, at=t + timedelta(hours=3)) == "fini"


def test_tableau_en_cours_d_abord():
    entries = [{"nom": "a", "etat": "fini", "mise_a_jour": S.now(), "val_ce": 0.1, "val_err": 0.05},
               {"nom": "b", "etat": "en cours", "mise_a_jour": S.now(), "pas": 500, "n_pas": 100000}]
    table = S.markdown_table(entries).splitlines()
    assert "`b`" in table[2] and "`a`" in table[3]
    assert "5.0 %" in table[3] and "500/100 000" in table[2]
    assert "Aucun" in S.markdown_table([])


def test_recopie_dans_la_feuille_de_route(tmp_path):
    road = tmp_path / "FEUILLE.md"
    road.write_text(f"avant\n{S.BEGIN}\nancien\n{S.END}\naprès\n", encoding="utf-8")
    S.update_roadmap(road, "nouveau")
    assert road.read_text(encoding="utf-8") == f"avant\n{S.BEGIN}\nnouveau\n{S.END}\naprès\n"
    road.write_text("pas de balises", encoding="utf-8")
    with pytest.raises(ValueError):
        S.update_roadmap(road, "x")


def test_train_run_ecrit_son_statut(tmp_path):
    data = D.load_data(seed=0, fold=0)
    _, history = T.train_run(data, "vat", seed=0, eps=2.0, status_dir=tmp_path, run_name="essai",
                             stage="recherche", **FAST)
    (entry,) = S.read_all(tmp_path)
    assert entry["etat"] == "fini" and entry["etape"] == "recherche" and entry["machine"] == "pc-essai"
    assert entry["pas"] == entry["n_pas"] == 20
    assert entry["val_ce"] == pytest.approx(history[-1]["ce"])   # validation seulement, jamais le test
    assert "test" not in json.dumps(entry)


def test_train_run_echec_ecrit(tmp_path):
    with pytest.raises(ValueError):
        T.train_run(D.load_data(seed=0), "vat", seed=0, eps=None, status_dir=tmp_path, run_name="raté", **FAST)
    (entry,) = S.read_all(tmp_path)
    assert entry["etat"] == "échec" and "eps" in entry["erreur"]


def test_script_statut_met_a_jour_la_feuille(tmp_path):
    S.write_status(tmp_path / "statut", "vat_eps1_seed0", etat="en cours", pas=10, n_pas=100)
    road = tmp_path / "FEUILLE.md"
    road.write_text(f"# Feuille\n{S.BEGIN}\n{S.END}\n", encoding="utf-8")
    script = ROOT / "scripts" / "statut.py"
    subprocess.run([sys.executable, str(script), "--dossier", str(tmp_path / "statut"), "--maj",
                    "--feuille", str(road)], check=True, capture_output=True)
    assert "`vat_eps1_seed0`" in road.read_text(encoding="utf-8")


def test_statut_impossible_a_ecrire_n_arrete_pas_l_entrainement(tmp_path, caplog):
    """Un suivi en panne ne coûte jamais un entraînement."""
    blocked = tmp_path / "occupe"
    blocked.write_text("un fichier à la place du dossier", encoding="utf-8")
    data = D.load_data(seed=0, fold=0)
    options = {"n_updates": 2, "batch_size_l": 16}
    reference, _ = T.train_run(data, "baseline", seed=0, **options)
    with caplog.at_level(logging.WARNING):
        model, history = T.train_run(data, "baseline", seed=0, status_dir=blocked, run_name="essai",
                                     **options)
    assert history[-1]["step"] == 2 and "Statut non écrit" in caplog.text
    for a, b in zip(reference.parameters(), model.parameters()):
        assert torch.equal(a, b)


def test_script_statut_lit_par_defaut_le_dossier_des_entrainements(tmp_path):
    """Sans --dossier, le script lit là où les configs font écrire les entraînements."""
    main = [ROOT / "configs" / f"{m}_{n}.yaml" for m in ("sup", "rpt", "vat", "vatent") for n in ("mlp", "cnn")]
    results = {load_config(path)["paths"]["results"] for path in main}  # les huit expériences principales
    assert len(results) == 1
    S.write_status(tmp_path / results.pop() / "statut", "vat_mlp_seed0", etat="en cours", pas=10, n_pas=100)
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "statut.py")], cwd=tmp_path, check=True,
                          capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert "`vat_mlp_seed0`" in done.stdout
