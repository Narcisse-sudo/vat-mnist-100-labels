"""Tests de train.py : perte par méthode, calendrier du learning rate, boucle
d'entraînement (reproductibilité, validation, TensorBoard, points de reprise)."""

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.models import MLP

# Réglages d'un entraînement rapide sur CPU.
FAST = dict(n_updates=20, eval_every=10, log_every=5, batch_size_ul=32)


@pytest.fixture(scope="module")
def data_fold0():
    """Bloc 0 de la graine 0 : 80 labels, 39 980 non labellisées, 20 de validation."""
    return D.load_data(seed=0, fold=0)


@pytest.fixture(scope="module")
def data_final():
    """Entraînement final de la graine 0 : 100 labels, pas de bloc de validation."""
    return D.load_data(seed=0)


def same_weights(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


# --------------------------------------------------------------------------- #
# compute_loss
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method, keys", [
    ("baseline", {"ce"}),
    ("rpt", {"ce", "lds"}),
    ("vat", {"ce", "lds"}),
    ("vat_entmin", {"ce", "lds", "ent"}),
])
def test_compute_loss_termes_par_methode(method, keys):
    torch.manual_seed(0)
    model = MLP().train()
    x_l, y_l, x_ul = torch.rand(16, 784), torch.randint(0, 10, (16,)), torch.rand(32, 784)
    loss, logs = T.compute_loss(model, x_l, y_l, x_ul, method, eps=2.0)
    assert set(logs) == keys
    assert all(isinstance(v, float) for v in logs.values())
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(sum(logs.values()), rel=1e-5)
    loss.backward()
    assert model.out.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("method, n_passes", [
    ("baseline", 1),
    ("rpt", 1 + 2),
    ("vat", 1 + 3),
    ("vat_entmin", 1 + 3 + 1),
])
def test_compute_loss_lots_separes(method, n_passes):
    torch.manual_seed(0)
    model = MLP().train()
    sizes = []
    hook = model.hidden[0].register_forward_hook(lambda m, inp, out: sizes.append(len(inp[0])))
    x_l, y_l, x_ul = torch.rand(16, 784), torch.randint(0, 10, (16,)), torch.rand(32, 784)
    T.compute_loss(model, x_l, y_l, x_ul, method, eps=2.0)
    hook.remove()
    assert sizes == [16] + [32] * (n_passes - 1)              # cross-entropy sur le lot labellisé seul


def test_compute_loss_arguments_invalides():
    model, x, y = MLP().train(), torch.rand(8, 784), torch.randint(0, 10, (8,))
    with pytest.raises(ValueError, match="méthode inconnue"):
        T.compute_loss(model, x, y, x, "vatt", eps=1.0)
    with pytest.raises(ValueError, match="eps est obligatoire"):
        T.compute_loss(model, x, y, x, "vat")
    T.compute_loss(model, x, y, x, "baseline")


# --------------------------------------------------------------------------- #
# make_optimizer
# --------------------------------------------------------------------------- #
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_make_optimizer_calendrier():
    optimizer, scheduler = T.make_optimizer(MLP(), lr=0.002, n_updates=100, decay_start=50)
    lrs = []
    for _ in range(101):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert lrs[0] == lrs[49] == lrs[50] == pytest.approx(0.002)
    assert lrs[75] == pytest.approx(0.001)
    assert lrs[100] == 0.0
    for bad in (100, -1):
        with pytest.raises(ValueError):
            T.make_optimizer(MLP(), 0.002, 100, bad)


# --------------------------------------------------------------------------- #
# train_run
# --------------------------------------------------------------------------- #
def test_train_run_reproductible_et_historique(data_fold0):
    m1, h1 = T.train_run(data_fold0, "vat", seed=0, eps=2.0, **FAST)
    m2, h2 = T.train_run(data_fold0, "vat", seed=0, eps=2.0, **FAST)
    assert [h["step"] for h in h1] == [10, 20]
    assert all(set(h) == {"step", "ce", "err"} for h in h1)
    assert h1 == h2 and same_weights(m1, m2)
    _, h3 = T.train_run(data_fold0, "vat", seed=1, eps=2.0, **FAST)
    assert h3 != h1


def test_train_run_sans_validation(data_final):
    model, history = T.train_run(data_final, "baseline", seed=0, **FAST)
    assert history == []
    assert model.training


def test_train_run_tensorboard(data_fold0, tmp_path):
    T.train_run(data_fold0, "vat_entmin", seed=0, eps=2.0, log_dir=tmp_path, image_every=10, **FAST)
    ea = EventAccumulator(str(tmp_path))
    ea.Reload()
    tags = set(ea.Tags()["scalars"])
    assert tags == {"perte/ce", "perte/lds", "perte/ent", "optim/lr",
                    "erreur/train", "exactitude/train", "ce/train",
                    "erreur/val", "exactitude/val", "ce/val",
                    "chiffres_predits/part_max", "chiffres_predits/sous_2_pourcent"}
    assert len(ea.Scalars("perte/ce")) == FAST["n_updates"] // FAST["log_every"]
    assert len(ea.Scalars("erreur/val")) == FAST["n_updates"] // FAST["eval_every"]
    assert set(ea.Tags()["images"]) == {"images/predictions_validation", "images/perturbations"}
    assert len(ea.Images("images/perturbations")) == FAST["n_updates"] // 10


def test_images_sans_effet_sur_l_entrainement(data_fold0, tmp_path):
    m1, h1 = T.train_run(data_fold0, "vat", seed=0, eps=2.0, **FAST)
    m2, h2 = T.train_run(data_fold0, "vat", seed=0, eps=2.0, log_dir=tmp_path, image_every=5, **FAST)
    assert h1 == h2 and same_weights(m1, m2)


def test_train_run_courbe_d_entrainement(data_final, tmp_path):
    ckpt = tmp_path / "run.pt"
    T.train_run(data_final, "baseline", seed=0, checkpoint_path=ckpt, **FAST)
    assert not list(tmp_path.glob("*_snapshots"))            # aucun instantané pour une courbe de test
    curve = torch.load(ckpt, weights_only=True)["train_curve"]
    assert [p["step"] for p in curve] == [10, 20]
    assert {"train_err", "train_ce", "lr", "loss_ce"} <= set(curve[0])
    assert "val_err" not in curve[0]


def test_train_run_reprise_identique(data_fold0, tmp_path, monkeypatch):
    ckpt = tmp_path / "run.pt"
    ref_model, ref = T.train_run(data_fold0, "vat", seed=0, eps=2.0, **FAST)

    original = T.save_checkpoint

    def coupe(path, state):
        original(path, state)
        if state["step"] == 10:
            raise KeyboardInterrupt("coupure simulée")

    monkeypatch.setattr(T, "save_checkpoint", coupe)
    with pytest.raises(KeyboardInterrupt):
        T.train_run(data_fold0, "vat", seed=0, eps=2.0, checkpoint_path=ckpt, checkpoint_every=10, **FAST)
    monkeypatch.setattr(T, "save_checkpoint", original)
    assert torch.load(ckpt, weights_only=True)["step"] == 10

    # Reprise : même historique et mêmes poids qu'un entraînement sans coupure.
    model, history = T.train_run(data_fold0, "vat", seed=0, eps=2.0, checkpoint_path=ckpt,
                                 checkpoint_every=10, **FAST)
    assert history == ref and same_weights(model, ref_model)
    assert not list(tmp_path.glob("*.tmp"))

    # Entraînement déjà terminé : relu tel quel, sans réentraîner.
    model, history = T.train_run(data_fold0, "vat", seed=0, eps=2.0, checkpoint_path=ckpt,
                                 checkpoint_every=10, **FAST)
    assert history == ref and same_weights(model, ref_model)


def test_train_run_refuse_un_autre_entrainement(data_fold0, tmp_path):
    ckpt = tmp_path / "run.pt"
    T.train_run(data_fold0, "vat", seed=0, eps=2.0, checkpoint_path=ckpt, **FAST)
    with pytest.raises(ValueError, match="vient d'un autre entraînement"):
        T.train_run(data_fold0, "vat", seed=0, eps=4.0, checkpoint_path=ckpt, **FAST)


@pytest.mark.filterwarnings("ignore::UserWarning")  # scheduler.step() sans gradient : sans effet ici
def test_make_optimizer_calendrier_step():
    optimizer, scheduler = T.make_optimizer(MLP(), lr=0.002, n_updates=20000, decay_start=None,
                                            schedule="step", lr_decay=0.9, decay_every=500)
    lrs = {}
    for step in range(10001):
        if step in (0, 499, 500, 5000, 10000):
            lrs[step] = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
    assert lrs[0] == lrs[499] == pytest.approx(0.002)                # constant sur les 500 premiers pas
    assert lrs[500] == pytest.approx(0.002 * 0.9)                    # x 0,9 au pas 500
    assert lrs[5000] == pytest.approx(0.002 * 0.9 ** 10)             # ≈ 0,0007
    assert lrs[10000] == pytest.approx(0.002 * 0.9 ** 20)            # ≈ 0,00024
    with pytest.raises(ValueError):
        T.make_optimizer(MLP(), 0.002, 100, None, schedule="cosinus")


def test_chiffres_predits_sans_effet_sur_le_reseau():
    """Le suivi des chiffres prédits ne change ni le mode, ni BatchNorm, ni la suite aléatoire."""
    class Constant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            logits = torch.zeros(len(x), 10)
            logits[:, 1] = 1.0
            return logits

    assert T.predicted_shares(Constant(), torch.zeros(20, 784)) == [0, 1] + [0] * 8
    torch.manual_seed(0)
    model = T.build_model("cnn", noise_std=0.5, dropout=0.5).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    images = torch.rand(50, 1, 28, 28)
    state = torch.get_rng_state()
    shares = T.predicted_shares(model, images)
    assert sum(shares) == pytest.approx(1.0) and model.training
    assert torch.equal(torch.get_rng_state(), state)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_chiffres_predits_dans_la_courbe(data_fold0, tmp_path):
    checkpoint = tmp_path / "point.pt"
    T.train_run(data_fold0, "baseline", seed=0, n_updates=4, eval_every=2, batch_size_l=16,
                checkpoint_path=checkpoint)
    curve = torch.load(checkpoint, weights_only=True)["train_curve"]
    assert [p["step"] for p in curve] == [2, 4]
    assert all(0.1 <= p["pred_part_max"] <= 1 and 0 <= p["pred_absents"] <= 9 for p in curve)
