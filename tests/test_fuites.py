"""Fuites de données : modifier des données interdites ne doit changer aucun poids.

Les données interdites (test, labels non labellisés, bloc de validation, bloc exclu) sont
remplacées par du bruit ou de faux labels, puis les poids sont comparés à ceux de
l'entraînement de référence. Des témoins vérifient que la comparaison détecte bien un
changement des données d'apprentissage.
"""

import pytest
import torch

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.models import flat_input

MODELS = ["mlp", "cnn"]
# Réseaux comme dans les configs (None : MLP par défaut de train_run).
MODEL_CONFIGS = {"mlp": None, "cnn": {"name": "cnn", "noise_std": 0.0, "dropout": 0.5}}
FOLDS = D.load_folds(0)


def _non_labellisees():
    mask = torch.ones(D.N_TRAIN, dtype=torch.bool)
    mask[torch.cat(FOLDS)] = False
    return mask


def _bruit(images, g):
    return torch.randint(0, 256, images.shape, dtype=torch.uint8, generator=g)


def test_remplace(t, g):
    t[2] = _bruit(t[2], g)
    t[3] = torch.randint(0, 10, t[3].shape, generator=g)


def labels_non_labellises(t, g):
    mask = _non_labellisees()
    t[1][mask] = torch.randint(0, 10, (int(mask.sum()),), generator=g)


def images_validation(t, g):
    t[0][FOLDS[0]] = _bruit(t[0][FOLDS[0]], g)


def labels_validation(t, g):
    t[1][FOLDS[0]] = (t[1][FOLDS[0]] + 1) % 10


def bloc_exclu(t, g):
    t[0][FOLDS[1]] = _bruit(t[0][FOLDS[1]], g)
    t[1][FOLDS[1]] = (t[1][FOLDS[1]] + 1) % 10


def temoin_labels(t, g):
    for fold in FOLDS[1:]:
        t[1][fold] = (t[1][fold] + 1) % 10


def temoin_images_non_labellisees(t, g):
    mask = _non_labellisees()
    t[0][mask] = _bruit(t[0][mask], g)


INTERDITES = [test_remplace, labels_non_labellises, images_validation, labels_validation]
test_remplace.__test__ = False  # altération, pas un test


@pytest.fixture(scope="module")
def tensors():
    return D.verify_data()


@pytest.fixture
def train(tensors, monkeypatch):
    """Entraîne quelques pas avec des données éventuellement altérées et renvoie les poids."""

    def run(model_name, method, alteration=None, exclude=(), **options):
        copies = [t.clone() for t in tensors]
        if alteration is not None:
            alteration(copies, torch.Generator().manual_seed(99))
        monkeypatch.setattr(D, "verify_data", lambda root=None, download=True: tuple(copies))
        data = D.load_data(seed=0, fold=0, exclude=exclude, flatten=flat_input(model_name))
        settings = {"n_updates": 6, "eval_every": 3, "log_every": 3, "batch_size_l": 32,
                    "batch_size_ul": 32, **options}
        model, _ = T.train_run(data, method, seed=0, eps=None if method == "baseline" else 2.0,
                               model_config=MODEL_CONFIGS[model_name], **settings)
        return {k: v.clone() for k, v in model.state_dict().items()}

    return run


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_rien_d_interdit_dans_les_donnees_chargees():
    data = D.load_data(seed=0, fold=0)
    assert set(data) == {"x_l", "y_l", "idx_l", "x_ul", "idx_ul", "x_val", "y_val", "idx_val"}
    assert not set(data["idx_val"].tolist()) & (set(data["idx_l"].tolist()) | set(data["idx_ul"].tolist()))


@pytest.mark.parametrize("method", T.METHODS)
@pytest.mark.parametrize("model_name", MODELS)
def test_donnees_interdites_sans_effet_sur_les_poids(train, model_name, method):
    reference = train(model_name, method)
    assert same(reference, train(model_name, method)), "entraînement non reproductible"
    for alteration in INTERDITES:
        assert same(reference, train(model_name, method, alteration)), alteration.__name__
    assert not same(reference, train(model_name, method, temoin_labels))
    if method != "baseline":
        assert not same(reference, train(model_name, method, temoin_images_non_labellisees))


@pytest.mark.parametrize("model_name", MODELS)
def test_bloc_exclu_sans_effet(train, model_name):
    reference = train(model_name, "vat", exclude=[1])
    assert same(reference, train(model_name, "vat", bloc_exclu, exclude=[1]))


@pytest.mark.parametrize("model_name", MODELS)
def test_evaluation_sans_effet_sur_les_poids(train, model_name):
    assert same(train(model_name, "vat", eval_every=2), train(model_name, "vat", eval_every=6))


@pytest.mark.parametrize("model_name", MODELS)
def test_reprise_exacte(train, model_name, tmp_path, monkeypatch):
    reference = train(model_name, "vat")
    save = T.save_checkpoint

    def interrupted(path, state):
        save(path, state)
        if state["step"] == 3:
            raise KeyboardInterrupt

    checkpoint = tmp_path / "point.pt"
    monkeypatch.setattr(T, "save_checkpoint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train(model_name, "vat", checkpoint_path=checkpoint, checkpoint_every=3)
    monkeypatch.setattr(T, "save_checkpoint", save)
    torch.manual_seed(12345)  # état aléatoire quelconque avant la reprise
    assert same(reference, train(model_name, "vat", checkpoint_path=checkpoint, checkpoint_every=3))
