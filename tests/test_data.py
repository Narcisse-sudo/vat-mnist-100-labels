import pytest
import torch

from vat_mnist import data as D

SEEDS = [int(s) for s in D.read_json(D.SPLITS_FILE)["graines"]]


@pytest.fixture(scope="module")
def mnist():
    return D.verify_data()


@pytest.mark.parametrize("seed", SEEDS)
def test_blocs_disjoints(seed):
    folds = D.load_folds(seed)
    labeled = torch.cat(folds)
    assert [len(f) for f in folds] == [20] * 5
    assert len(labeled.unique()) == 100
    assert labeled.min() >= 0 and labeled.max() < D.N_TRAIN


@pytest.mark.parametrize("seed", SEEDS)
def test_blocs_equilibres(mnist, seed):
    y_train = mnist[1]
    for fold in D.load_folds(seed):
        assert torch.bincount(y_train[fold], minlength=10).tolist() == [2] * 10


@pytest.mark.parametrize("fold", range(D.N_FOLDS))
def test_aucune_fuite(fold):
    d = D.load_data(seed=0, fold=fold)
    val, labeled, unlabeled = (set(d[k].tolist()) for k in ("idx_val", "idx_l", "idx_ul"))
    assert not val & labeled
    assert not val & unlabeled
    assert labeled <= unlabeled
    assert (len(labeled), len(val), len(unlabeled)) == (80, 20, D.N_TRAIN - 20)
    assert "y_ul" not in d and "x_test" not in d


def test_blocs_exclus():
    folds = D.load_folds(0)
    d = D.load_data(seed=0, fold=1, exclude=[3])
    labeled, val, unlabeled = (set(d[k].tolist()) for k in ("idx_l", "idx_val", "idx_ul"))
    excluded = set(folds[3].tolist())
    assert not excluded & (labeled | val | unlabeled)         # bloc externe invisible
    assert (len(labeled), len(val), len(unlabeled)) == (60, 20, D.N_TRAIN - 40)
    d = D.load_data(seed=0, fold=None, exclude=[3])
    assert len(d["x_l"]) == 80 and "x_val" not in d
    for bad in ([5], [1]):
        with pytest.raises(ValueError):
            D.load_data(seed=0, fold=1, exclude=bad)


def test_entrainement_final():
    d = D.load_data(seed=0)
    assert d["x_l"].shape == (100, 784)
    assert d["x_ul"].shape == (D.N_TRAIN, 784)
    assert "x_val" not in d and "x_test" not in d


def test_test_sur_demande_et_format_cnn():
    d = D.load_data(seed=0, flatten=False, include_test=True)
    assert d["x_test"].shape == (10_000, 1, 28, 28)
    assert d["x_l"].shape == (100, 1, 28, 28)
    assert d["x_l"].min() >= 0 and d["x_l"].max() <= 1


def test_standardisation_sur_apprentissage_seul(mnist):
    d = D.load_data(seed=0, fold=0, standardize=True)
    assert abs(d["x_ul"].mean().item()) < 1e-3
    assert abs(d["x_ul"].std().item() - 1) < 1e-3
    attendu = (mnist[0].float() / 255)[d["idx_ul"]].mean()
    assert torch.isclose(d["mean"], attendu)


def test_empreinte_modifiee_detectee(monkeypatch, tmp_path):
    faux = D.read_json(D.CHECKSUMS_FILE)
    faux["jeux"]["apprentissage"] = "0" * 32
    chemin = tmp_path / "data_checksums.json"
    chemin.write_text(D.json.dumps(faux), encoding="utf-8")
    monkeypatch.setattr(D, "CHECKSUMS_FILE", chemin)
    with pytest.raises(ValueError, match="Empreinte MD5"):
        D.verify_data()


def test_arguments_invalides():
    with pytest.raises(ValueError):
        D.load_data(fold=5)
    with pytest.raises(ValueError):
        D.load_data(seed=99)


def test_mini_lots():
    x = torch.arange(100)
    a = D.infinite_batches(x, batch_size=64, seed=1)
    b = D.infinite_batches(x, batch_size=64, seed=1)
    for _ in range(3):
        (la,), (lb,) = next(a), next(b)
        assert len(la.unique()) == 64
        assert torch.equal(la, lb)
    with pytest.raises(ValueError):
        D.infinite_batches(x, batch_size=101, seed=0)
