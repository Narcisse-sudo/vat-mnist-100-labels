"""Tests de la règle des régularisations de la baseline (validation seulement)."""

import json

import pytest

from vat_mnist import regularisation as R

BASE = [0.1263, 0.2562, 0.1679, 0.2003, 0.0488]   # sup_cnn retenu, CE par bloc


def test_phase1_passe_a_4_blocs_et_moyenne_plus_basse():
    v = [0.10, 0.20, 0.15, 0.30, 0.04]            # gagne 4 blocs sur 5
    out = R.phase1(v, BASE)
    assert out["gagnes"] == 4 and out["passe"]


def test_phase1_ne_passe_pas_a_3_blocs():
    v = [0.10, 0.20, 0.15, 0.30, 0.10]            # gagne 3 blocs
    assert R.phase1(v, BASE)["gagnes"] == 3 and not R.phase1(v, BASE)["passe"]


def test_phase1_4_blocs_mais_moyenne_plus_haute_ne_passe_pas():
    v = [0.12, 0.25, 0.16, 0.19, 0.50]            # 4 blocs gagnés, un bloc très mauvais
    out = R.phase1(v, BASE)
    assert out["gagnes"] == 4 and out["ce_variante"] > out["ce_baseline"] and not out["passe"]


def test_phase1_egalite_n_est_pas_un_bloc_gagne():
    assert R.phase1(BASE, BASE)["gagnes"] == 0


def test_blocs_differents_refuses():
    with pytest.raises(ValueError):
        R.phase1([0.1, 0.2], BASE)


@pytest.mark.parametrize("scale, verdict", [((0.9, 0.9, 0.9), "confirmée"),
                                            ((0.9, 0.9, 1.1), "gain fragile"),
                                            ((0.9, 1.1, 1.1), "rejetée")])
def test_phase2_trois_forces(scale, verdict):
    forces = {f: [x * s for x in BASE] for f, s in zip(("a", "b", "c"), scale)}
    assert R.phase2(forces, BASE)["verdict"] == verdict


@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_phase2_refuse_un_nombre_de_forces_different_de_trois(n):
    forces = {f"f{i}": list(BASE) for i in range(n)}
    with pytest.raises(ValueError, match="3 forces attendues"):
        R.phase2(forces, BASE)


def test_phase2_egalite_compte_comme_non_superieure():
    forces = {f: list(BASE) for f in ("a", "b", "c")}
    assert R.phase2(forces, BASE)["verdict"] == "confirmée"


def search_file(tmp_path, name, essais, retenu, termine=True):
    path = tmp_path / name
    path.write_text(json.dumps({"termine": termine, "etapes": [{"retenu": retenu, "essais": essais}]}),
                    encoding="utf-8")
    return path


def test_lecture_des_fichiers_de_recherche(tmp_path):
    essais = [{"valeurs": {"dropout2d": p}, "ce_blocs": [p] * 5} for p in (0.05, 0.1, 0.2)]
    path = search_file(tmp_path, "a.json", essais, {"dropout2d": 0.1})
    assert R.blocs_retenus(path) == [0.1] * 5
    assert R.blocs_par_valeur(path, "dropout2d") == {0.05: [0.05] * 5, 0.1: [0.1] * 5, 0.2: [0.2] * 5}


def test_recherche_inachevee_refusee(tmp_path):
    path = search_file(tmp_path, "b.json", [], {}, termine=False)
    with pytest.raises(ValueError, match="inachevée"):
        R.blocs_retenus(path)
