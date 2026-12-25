"""Protocole commun : réglages de départ, optimiseurs, baisses du learning rate et
reprise de la recherche."""

import copy
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

import vat_mnist.train as T
from vat_mnist import data as D
from vat_mnist.models import MLP
from vat_mnist.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
N_PAS = 67_878                                  # même budget pour les huit configurations
GRID = [0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
ALL_CONFIGS = sorted(CONFIGS / f"{m}_{n}.yaml" for m in ("sup", "rpt", "vat", "vatent") for n in ("mlp", "cnn"))
VARIANTES = {"rpt_cnn_large", "rpt_mlp_iter"}  # à côté des huit : grille de ε élargie, version courte


@pytest.mark.parametrize("path", ALL_CONFIGS, ids=lambda p: p.stem)
def test_reglages_de_depart(path):
    cfg = load_config(path)
    train = cfg["train"]
    assert (train["n_updates"], train["lr"], train["optimizer"], train["lr_schedule"]) \
        == (N_PAS, 0.002, "adam", "linear")
    assert train["decay_start"] is None                    # linéaire après la moitié : 33 939 pas
    assert train["warmup_epochs"] == 0                     # point de départ sans montée progressive
    assert (train["batch_size_l"], train["batch_size_ul"]) == (64, 256)
    assert cfg["nested"]["n_updates"] == N_PAS
    assert cfg["model"]["noise_std"] == 0.5
    assert cfg["hpo"]["n_updates"] == N_PAS and cfg["hpo"]["seed"] == 0
    if cfg["method"]["name"] != "baseline":
        assert cfg["hpo"]["etapes"][0]["eps"] == GRID
        assert cfg["method"]["xi"] == 0.01 and cfg["method"]["alpha"] == 1.0


def test_huit_experiences():
    assert [p.stem for p in ALL_CONFIGS] == sorted(f"{m}_{n}" for m in ("sup", "rpt", "vat", "vatent")
                                                   for n in ("mlp", "cnn"))
    assert all(p.exists() for p in ALL_CONFIGS)
    # tout autre fichier de configs/ est une variante connue : elle a ses propres tests
    assert {p.stem for p in CONFIGS.glob("*.yaml")} - {p.stem for p in ALL_CONFIGS} == VARIANTES


@pytest.mark.parametrize("name", ["adam", "adamw", "radam"])
def test_deplacement_proportionnel_au_learning_rate(name):
    """Propriété utilisée par le pas aléatoire : un pas deux fois plus court se déduit du pas complet."""
    torch.manual_seed(0)
    model = torch.nn.Linear(5, 3).double()
    optimizer, _ = T.make_optimizer(model, 0.01, 100, 50, schedule="random", optimizer=name)
    x = torch.rand(8, 5, dtype=torch.float64)
    for _ in range(3):  # état interne non nul (moments)
        optimizer.zero_grad()
        model(x).pow(2).mean().backward()
        optimizer.step()
    optimizer.zero_grad()
    model(x).pow(2).mean().backward()

    def move(lr):
        other = copy.deepcopy(model)
        for p, q in zip(other.parameters(), model.parameters()):
            p.grad = q.grad.clone()
        opt = type(optimizer)(other.parameters(), lr=lr)
        state = copy.deepcopy(optimizer.state_dict())
        state["param_groups"][0]["lr"] = lr
        opt.load_state_dict(state)
        opt.step()
        return torch.cat([(p - q).detach().flatten() for p, q in zip(other.parameters(), model.parameters())])

    assert torch.allclose(move(0.005), 0.5 * move(0.01), rtol=1e-9, atol=1e-15)


def quadratic(lr):
    w = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.Adam([w], lr=lr)
    w.grad = torch.tensor([2.0])
    return w, optimizer, lambda seed: float((w.detach() ** 2).sum())


def test_pas_aleatoire_accepte_une_baisse():
    w, optimizer, loss = quadratic(0.1)
    assert T.backtracking_step(optimizer, loss, lr_max=1.0) == (0, True)
    assert w.item() == pytest.approx(0.9, abs=1e-5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.11)  # x 1,1


def test_pas_aleatoire_reduit_puis_plafonne():
    torch.manual_seed(0)
    w, optimizer, loss = quadratic(5.0)                    # pas trop grand : la perte monte
    reductions, accepted = T.backtracking_step(optimizer, loss, lr_max=5.0)
    assert accepted and 1 <= reductions <= 5
    assert abs(w.item()) < 1.0 and optimizer.param_groups[0]["lr"] < 5.0
    w, optimizer, loss = quadratic(0.1)
    T.backtracking_step(optimizer, loss, lr_max=0.1)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)   # plafond


def test_pas_aleatoire_echec_poids_inchanges():
    torch.manual_seed(0)
    w, optimizer, _ = quadratic(0.1)
    assert T.backtracking_step(optimizer, lambda seed: 1.0, lr_max=0.1) == (5, False)
    assert w.item() == 1.0 and 1e-6 <= optimizer.param_groups[0]["lr"] < 0.1


@pytest.mark.parametrize("optimizer", ["adam", "adamw", "radam"])
@pytest.mark.parametrize("schedule, warmup", [("linear", 0), ("step", 0), ("random", 0), ("cosine", 0),
                                              ("sqrt", 1), ("random", 1)])
def test_optimiseurs_et_baisses_reprise_exacte(tmp_path, monkeypatch, optimizer, schedule, warmup):
    data = D.load_data(seed=0, fold=0)
    options = {"eps": 2.0, "optimizer": optimizer, "lr_schedule": schedule, "decay_every": 2,
               "warmup_epochs": warmup,
               "n_updates": 6, "eval_every": 3, "log_every": 3, "batch_size_l": 16, "batch_size_ul": 16}
    reference, history = T.train_run(data, "vat", seed=0, **options)
    save = T.save_checkpoint

    def interrupted(path, state):
        save(path, state)
        if state["step"] == 3:
            raise KeyboardInterrupt

    checkpoint = tmp_path / "point.pt"
    monkeypatch.setattr(T, "save_checkpoint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        T.train_run(data, "vat", seed=0, checkpoint_path=checkpoint, checkpoint_every=3, **options)
    monkeypatch.setattr(T, "save_checkpoint", save)
    torch.manual_seed(123)
    resumed, resumed_history = T.train_run(data, "vat", seed=0, checkpoint_path=checkpoint,
                                           checkpoint_every=3, **options)
    assert resumed_history == history
    for a, b in zip(reference.parameters(), resumed.parameters()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="autre entraînement"):
        T.train_run(data, "vat", seed=0, checkpoint_path=checkpoint,
                    **{**options, "optimizer": "adam" if optimizer != "adam" else "radam"})


def test_pas_aleatoire_sans_effet_sur_les_statistiques_de_batch_norm():
    """Les évaluations de la perte du pas aléatoire ne modifient pas les moyennes de BatchNorm."""
    torch.manual_seed(0)
    model, x = MLP().train(), torch.rand(32, 784)
    before = model.hidden[0][1].running_mean.clone()
    with torch.random.fork_rng(), T.frozen_bn_stats(model):
        T.compute_loss(model, x, torch.randint(0, 10, (32,)), x, "vat_entmin", eps=2.0)
    assert torch.equal(model.hidden[0][1].running_mean, before)


@pytest.mark.parametrize("key, value", [("optimizer", "sgd"), ("lr_schedule", "cosinus")])
def test_reglage_inconnu_refuse(tmp_path, key, value):
    cfg = yaml.safe_load((CONFIGS / "vat_mlp.yaml").read_text(encoding="utf-8"))
    cfg["train"][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_recherche_reprend_au_dernier_point_apres_coupure(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("script_hpo", ROOT / "scripts" / "hpo.py")
    hpo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hpo)

    def config(folder):
        cfg = yaml.safe_load((CONFIGS / "vat_mlp.yaml").read_text(encoding="utf-8"))
        cfg["hpo"].update(etapes=[{"eps": [1.0]}], n_updates=4, eval_every=2, image_every=None)
        cfg["train"].update(log_every=2, checkpoint_every=2, batch_size_l=16, batch_size_ul=16)
        cfg["paths"] = {"storage": f"sqlite:///{(folder / 'o.db').as_posix()}", "checkpoints": str(folder / "ckpt"),
                        "logs": str(folder / "logs"), "results": str(folder / "res"),
                        "figures": str(folder / "fig")}
        folder.mkdir()
        path = folder / "vat_mlp.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        return path

    def run(path):
        monkeypatch.setattr(sys, "argv", ["hpo.py", "--config", str(path)])
        hpo.main()
        return hpo.optuna.load_study(study_name="vat_mlp_seed0_etape1_eps",
                                     storage=load_config(path)["paths"]["storage"])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # égalité exacte : CPU
    reference = run(config(tmp_path / "continu"))
    path = config(tmp_path / "coupe")
    save, saved = T.save_checkpoint, []

    def interrupted(file, state):
        save(file, state)
        saved.append(Path(file).name)
        if len(saved) == 5:  # milieu du troisième bloc
            raise KeyboardInterrupt

    monkeypatch.setattr(T, "save_checkpoint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(path)
    monkeypatch.setattr(T, "save_checkpoint", save)
    study = run(path)
    assert study.best_value == reference.best_value
    assert not list((tmp_path / "coupe" / "ckpt" / "hpo").glob("*.pt"))  # points de reprise nettoyés


def schedule_of(schedule, warmup=0, n_updates=100_000, epoch=156):
    """Facteur du learning rate au pas de rang ``t + 1``."""
    optimizer, scheduler = T.make_optimizer(torch.nn.Linear(2, 2), 0.002, n_updates, n_updates // 2,
                                            schedule=schedule, warmup=warmup, epoch=epoch)
    return scheduler.lr_lambdas[0]


def test_cosinus_du_cours():
    factor = schedule_of("cosine")
    for t in (0, 25_000, 50_000, 75_000, 100_000):
        assert factor(t) == pytest.approx(0.5 * (1 + math.cos(math.pi * t / 100_000)), abs=1e-12)
    assert factor(0) == 1 and factor(50_000) == pytest.approx(0.5) and factor(100_000) == pytest.approx(0)


def test_racine_en_epoques():
    factor = schedule_of("sqrt")
    assert factor(0) == factor(156) == 1                       # taux de départ pendant la 1re époque
    assert factor(4 * 156) == pytest.approx(0.5)               # 4e époque : divisé par 2
    assert factor(100 * 156) == pytest.approx(0.1)
    assert 0.002 * factor(50_000) == pytest.approx(0.002 / math.sqrt(50_000 / 156))


def test_montee_progressive():
    warm = schedule_of("linear", warmup=780)
    assert warm(0) == pytest.approx(1 / 780) and warm(389) == pytest.approx(0.5)
    assert warm(779) == warm(780) == warm(50_000) == 1 and warm(75_000) == pytest.approx(0.5)
    both = schedule_of("sqrt", warmup=780)                     # montée puis baisse, comme au cours
    assert both(779) == pytest.approx(1 / math.sqrt(779 / 156))
    assert both(77) < both(300) < both(779) > both(2000)
    optimizer, _ = T.make_optimizer(torch.nn.Linear(2, 2), 0.002, 10, 5, schedule="random", warmup=4)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0005)


@pytest.mark.parametrize("schedule", ["sqrt", "random"])
def test_epoque_comptee_sur_les_images_sans_label(tmp_path, monkeypatch, schedule):
    """Avec des lots de 19 990 images sur 39 980, une époque dure 2 pas."""
    ceilings, original = [], T.backtracking_step

    def record(optimizer, loss_at, lr_max, **kwargs):
        ceilings.append(lr_max)
        return original(optimizer, loss_at, lr_max, **kwargs)

    monkeypatch.setattr(T, "backtracking_step", record)
    checkpoint = tmp_path / "point.pt"
    T.train_run(D.load_data(seed=0, fold=0), "baseline", seed=0, n_updates=6, eval_every=1, batch_size_l=16,
                batch_size_ul=19_990, lr_schedule=schedule, warmup_epochs=2 if schedule == "random" else 0,
                checkpoint_path=checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    if schedule == "random":   # plafond : montée sur 2 époques = 4 pas
        assert ceilings == pytest.approx([0.002 * f for f in (0.25, 0.5, 0.75, 1, 1, 1)])
        assert all(p["lr"] <= 0.002 * min(1, p["step"] / 4) + 1e-12 for p in saved["train_curve"])
    else:                      # learning rate du pas suivant
        expected = [0.002 / math.sqrt(max(1, step / 2)) for step in range(1, 7)]
        assert [p["lr"] for p in saved["train_curve"]] == pytest.approx(expected)
    assert saved["config"]["warmup_epochs"] == (2 if schedule == "random" else 0)


@pytest.mark.parametrize("value", [-1, 1.5])
def test_montee_invalide_refusee(tmp_path, value):
    cfg = yaml.safe_load((CONFIGS / "vat_cnn.yaml").read_text(encoding="utf-8"))
    cfg["train"]["warmup_epochs"] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="warmup_epochs"):
        load_config(path)
