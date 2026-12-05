"""Recherche des hyperparamètres par étapes : protocole, règles de choix, reprise,
réglages repris et relus par l'entraînement final, et absence d'usage du test."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import optuna
import pytest
import torch
import yaml

from vat_mnist import data as D
from vat_mnist import search as S
from vat_mnist.evaluate import evaluate
from vat_mnist.models import build_model
from vat_mnist.train import save_network
from vat_mnist.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
optuna.logging.set_verbosity(optuna.logging.WARNING)

EPS = [0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
LR = [0.001, 0.002, 0.003]
FIN = [{"lr": LR}, {"lr_schedule": ["linear", "step", "random"]},
       {"optimizer": ["adam", "adamw", "radam"], "lr": LR}]


@pytest.mark.parametrize("network", ["mlp", "cnn"])
def test_etapes_du_protocole(network):
    stages = {m: load_config(CONFIGS / f"{m}_{network}.yaml")["hpo"] for m in ("sup", "rpt", "vat", "vatent")}
    end = FIN
    if network == "cnn":  # le CNN compare en plus cosinus, 1/√t et la montée progressive
        end = [FIN[0], {"lr_schedule": ["linear", "step", "random", "cosine", "sqrt"]},
               {"warmup_epochs": [0, 5]}, FIN[2]]
    assert stages["vat"]["etapes"] == [
        {"eps": EPS}, {"xi": [1e-6, 1e-4, 1e-2, 1e-1]}, {"noise_std": [0.0, 0.5]},
        {"alpha": [0.5, 1.0, 2.0]}, {"n_power": [1, 2]}, *end]
    assert stages["sup"]["etapes"] == [{"noise_std": [0.0, 0.5]}, *end]
    for method in ("rpt", "vatent"):
        assert stages[method]["etapes"] == [{"eps": EPS}]
        assert stages[method]["reprend"] == f"vat_{network}.yaml"
    assert stages["sup"]["reprend"] is None and stages["vat"]["reprend"] is None


def test_regles_de_choix():
    results = [({"n_power": 1}, 0.3), ({"n_power": 2}, 0.2)]
    assert S.select_best(results, {"n_power": 1}) == {"n_power": 2}
    tie = [({"n_power": 1}, 0.2), ({"n_power": 2}, 0.2)]
    assert S.select_best(tie, {"n_power": 2}) == {"n_power": 2}    # égalité : on garde l'existant
    assert S.select_best(tie, {"n_power": 3}) == {"n_power": 1}    # sinon le premier de la grille
    assert S.select_best([({"eps": 1.0}, math.inf), ({"eps": 2.0}, 0.9)], {"eps": None}) == {"eps": 2.0}
    with pytest.raises(S.SearchError, match="finie"):
        S.select_best([({"eps": 1.0}, math.inf)], {"eps": None})
    stage = {"alpha": [0.5, 1.0, 2.0], "noise_std": [0.0, 0.5]}
    assert S.on_grid_edge(stage, {"alpha": 2.0, "noise_std": 0.0}) == ["alpha"]  # 2 valeurs : pas de bord
    assert S.on_grid_edge(stage, {"alpha": 1.0, "noise_std": 0.5}) == []


@pytest.mark.parametrize("source, change", [
    ("sup_mlp", {"etapes": [{"eps": [1.0]}]}),                      # la baseline n'a pas de ε
    ("sup_mlp", {"reprend": "vat_mlp.yaml"}),
    ("rpt_mlp", {"etapes": [{"eps": [1.0]}, {"n_power": [1, 2]}]}),  # K sans effet sur RPT
    ("vat_mlp", {"etapes": [{"xi": [0.01]}, {"eps": [1.0]}]}),       # ε d'abord
    ("vat_mlp", {"etapes": [{"eps": [1.0, 1.0]}]}),
    ("vat_mlp", {"etapes": [{"eps": [1.0]}, {"xi": ["1e-6"]}]}),     # texte au lieu d'un nombre
    ("vat_mlp", {"etapes": [{"eps": [1.0]}, {"optimizer": ["sgd"]}]}),
    ("vat_mlp", {"etapes": [{"eps": [1.0]}, {"batch_size_l": [32]}]}),
    ("vat_mlp", {"etapes": []}),
])
def test_etapes_invalides_refusees(tmp_path, source, change):
    cfg = yaml.safe_load((CONFIGS / f"{source}.yaml").read_text(encoding="utf-8"))
    cfg["hpo"].update(change)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="hpo"):
        load_config(path)


# --------------------------------------------------------------------------- #
# Déroulement : les vraies configs, avec un faux apprentissage
# --------------------------------------------------------------------------- #
LOADED, REAL_LOAD_DATA = {}, D.load_data


@pytest.fixture
def data_in_memory(monkeypatch):
    """Chaque jeu n'est lu qu'une fois : ces tests le demandent des centaines de fois."""
    def load(seed=0, fold=None, flatten=True):
        key = (seed, fold, flatten)
        if key not in LOADED:
            LOADED[key] = REAL_LOAD_DATA(seed=seed, fold=fold, flatten=flatten)
        return LOADED[key]

    monkeypatch.setattr(D, "load_data", load)


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_configs(folder, names=("vat_mlp", "rpt_mlp"), change=None):
    """Copies des configs du projet, avec les dossiers dans ``folder`` et de petits lots."""
    paths = {}
    for name in names:
        cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
        cfg["paths"] = {k: (folder / k).as_posix() for k in ("checkpoints", "logs", "results", "figures")}
        cfg["paths"]["storage"] = f"sqlite:///{(folder / 'optuna.db').as_posix()}"
        cfg["train"].update(batch_size_l=16, batch_size_ul=16, image_every=None)
        if change:
            change(name, cfg)
        paths[name] = folder / f"{name}.yaml"
        paths[name].write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return paths


def score(eps, s, schedule_gain):
    """Entropie croisée inventée : chaque bon réglage la diminue."""
    gain = (0.1 * (eps == 2.0) + 0.05 * (s["xi"] == 1e-4) + 0.04 * (s["model_config"]["noise_std"] == 0.0)
            + 0.03 * (s["alpha"] == 2.0) + 0.02 * (s["lr"] == 0.003 and s["optimizer"] == "adam")
            + schedule_gain * (s["lr_schedule"] == "step")
            + 0.1 * (s["optimizer"] == "radam" and s["lr"] == 0.002))
    return 1.0 - gain


def fake_checkpoint(kwargs, history):
    """Point de reprise du dernier pas, comme celui qu'écrit train_run."""
    path = Path(kwargs["checkpoint_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {}, "config": {"n_updates": kwargs["n_updates"]},
                "step": kwargs["n_updates"], "history": history}, path)


class FakeTraining:
    """Remplace train_run dans scripts/hpo.py et garde la trace des appels."""

    def __init__(self, schedule_gain=0.015, stop_after=None, nan_eps=None):
        self.calls, self.schedule_gain, self.stop_after, self.nan_eps = [], schedule_gain, stop_after, nan_eps

    def __call__(self, data, method, seed, eps, **kwargs):
        # Une recherche n'apprend et ne mesure que sur les blocs : jamais le test.
        assert "x_test" not in data and len(data["y_val"]) == 20 and len(data["y_l"]) == 80
        assert not set(data["idx_val"].tolist()) & set(data["idx_ul"].tolist())
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise KeyboardInterrupt
        self.calls.append({"method": method, "eps": eps, **kwargs})
        ce = math.nan if eps == self.nan_eps else score(eps, kwargs, self.schedule_gain)
        history = [{"step": kwargs["n_updates"], "ce": ce, "err": 0.05}]
        fake_checkpoint(kwargs, history)
        return None, history


def search(monkeypatch, path, fake, *args):
    hpo = load_script("hpo")
    monkeypatch.setattr(hpo, "train_run", fake)
    monkeypatch.setattr(sys, "argv", ["hpo.py", "--config", str(path), *map(str, args)])
    hpo.main()


def choice(folder, experiment, seed=0):
    return json.loads((folder / "results" / "recherche" / f"{experiment}_seed{seed}.json")
                      .read_text(encoding="utf-8"))


BEST = {"eps": 2.0, "xi": 1e-4, "noise_std": 0.0, "alpha": 2.0, "n_power": 1,
        "lr": 0.002, "lr_schedule": "step", "optimizer": "radam"}


@pytest.mark.parametrize("schedule_gain, schedule, n_configs", [(0.015, "step", 28), (-0.015, "linear", 26)])
@pytest.mark.usefixtures("data_in_memory")
def test_recherche_vat_etape_par_etape(tmp_path, monkeypatch, schedule_gain, schedule, n_configs):
    paths = write_configs(tmp_path)
    fake = FakeTraining(schedule_gain)
    search(monkeypatch, paths["vat_mlp"], fake)
    saved = choice(tmp_path, "vat_mlp")

    assert saved["termine"] and saved["reglages"] == {**BEST, "lr_schedule": schedule}
    assert [e["reglages"] for e in saved["etapes"]][:5] == [["eps"], ["xi"], ["noise_std"], ["alpha"], ["n_power"]]
    # Nombre d'entraînements : une configuration déjà évaluée n'est pas refaite.
    assert len(fake.calls) == 5 * n_configs
    keys = {json.dumps([c["eps"], c["xi"], c["alpha"], c["n_power"], c["model_config"]["noise_std"],
                        c["lr"], c["lr_schedule"], c["optimizer"]]) for c in fake.calls}
    assert len(keys) == n_configs
    # Chaque étape part des réglages retenus avant elle.
    xi_calls = [c for c in fake.calls
                if c["xi"] != 0.01 and c["alpha"] == 1.0 and c["model_config"]["noise_std"] == 0.5]
    assert xi_calls and all(c["eps"] == 2.0 for c in xi_calls)
    assert all(c["eps"] == 2.0 and c["xi"] == 1e-4 for c in fake.calls[-5:])
    # Égalité à l'étape K : la valeur en place est gardée ; bords de grille signalés.
    assert saved["etapes"][4]["retenu"] == {"n_power": 1}
    assert saved["etapes"][3]["au_bord"] == ["alpha"] and saved["etapes"][5]["au_bord"] == ["lr"]
    assert saved["etapes"][0]["au_bord"] == []
    assert sum(t["repris_de"] is not None for e in saved["etapes"] for t in e["essais"]) \
        == sum(len(e["essais"]) for e in saved["etapes"]) - n_configs
    assert len(list((tmp_path / "figures" / "hpo").glob("vat_mlp_*.png"))) == 8
    # Un réseau gardé par configuration et par bloc, cité par chaque essai ; plus de point de reprise.
    cited = [n for e in saved["etapes"] for t in e["essais"] for n in t["reseaux"]]
    stored = list((tmp_path / "checkpoints" / "hpo" / "reseaux").glob("*.pt"))
    assert len(set(cited)) == len(stored) == 5 * n_configs and all(Path(n).exists() for n in cited)
    assert not list((tmp_path / "checkpoints" / "hpo").glob("*.pt"))

    search(monkeypatch, paths["vat_mlp"], fake)                    # relancée : rien à refaire
    assert len(fake.calls) == 5 * n_configs and choice(tmp_path, "vat_mlp") == saved


@pytest.mark.usefixtures("data_in_memory")
def test_recherche_coupee_puis_reprise(tmp_path, monkeypatch):
    paths = write_configs(tmp_path)
    with pytest.raises(KeyboardInterrupt):                          # coupure au milieu de l'étape 2
        search(monkeypatch, paths["vat_mlp"], FakeTraining(stop_after=52))
    assert not choice(tmp_path, "vat_mlp")["termine"]
    with pytest.raises(SystemExit, match="inachevée"):              # rien ne l'utilise avant la fin
        search(monkeypatch, paths["rpt_mlp"], FakeTraining())
    train = load_script("train")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(paths["vat_mlp"])])
    with pytest.raises(SystemExit, match="inachevée"):
        train.main()

    fake = FakeTraining()
    search(monkeypatch, paths["vat_mlp"], fake)
    assert choice(tmp_path, "vat_mlp")["reglages"] == BEST
    assert len(fake.calls) == 5 * 28 - 50                           # 10 configurations finies : non refaites


@pytest.mark.usefixtures("data_in_memory")
def test_rpt_reprend_les_reglages_communs(tmp_path, monkeypatch):
    paths = write_configs(tmp_path)
    with pytest.raises(SystemExit, match="lancez d'abord"):
        search(monkeypatch, paths["rpt_mlp"], FakeTraining())
    search(monkeypatch, paths["vat_mlp"], FakeTraining())
    fake = FakeTraining()
    search(monkeypatch, paths["rpt_mlp"], fake)
    assert len(fake.calls) == 45 and {c["eps"] for c in fake.calls} == set(EPS)
    for c in fake.calls:
        assert (c["lr"], c["lr_schedule"], c["optimizer"], c["alpha"], c["xi"]) == (0.002, "step", "radam", 2.0, 1e-4)
        assert c["model_config"]["noise_std"] == 0.0 and c["method"] == "rpt"
    saved = choice(tmp_path, "rpt_mlp")
    assert saved["reglages"] == {"eps": 2.0}
    assert saved["repris"] == {k: v for k, v in BEST.items() if k not in ("eps", "n_power")}


@pytest.mark.usefixtures("data_in_memory")
def test_reprise_d_un_autre_reseau_refusee(tmp_path, monkeypatch):
    def other_network(name, cfg):
        if name == "rpt_cnn":
            cfg["hpo"]["reprend"] = "vat_mlp.yaml"

    paths = write_configs(tmp_path, ("vat_mlp", "rpt_cnn"), other_network)
    with pytest.raises(SystemExit, match="config VAT du réseau cnn"):
        search(monkeypatch, paths["rpt_cnn"], FakeTraining())


@pytest.mark.usefixtures("data_in_memory")
def test_recherche_aux_reglages_differents_refusee(tmp_path, monkeypatch):
    paths = write_configs(tmp_path)
    search(monkeypatch, paths["vat_mlp"], FakeTraining())
    path = tmp_path / "results" / "recherche" / "vat_mlp_seed0.json"
    before = path.read_bytes()
    # Un essai court, même avec une autre base, n'écrase pas la recherche enregistrée.
    with pytest.raises(SystemExit, match="autres réglages"):
        search(monkeypatch, paths["vat_mlp"], FakeTraining(), "--n-updates", 6,
               "--storage", f"sqlite:///{(tmp_path / 'essai.db').as_posix()}")
    assert path.read_bytes() == before


@pytest.mark.usefixtures("data_in_memory")
def test_divergence(tmp_path, monkeypatch):
    paths = write_configs(tmp_path)
    search(monkeypatch, paths["vat_mlp"], FakeTraining(nan_eps=0.05))
    saved = choice(tmp_path, "vat_mlp")
    assert saved["etapes"][0]["essais"][0]["ce"] == math.inf and saved["reglages"] == BEST


def train_final(monkeypatch, path, *args):
    train = load_script("train")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(path), "--n-updates", "2", *map(str, args)])
    train.main()


def checkpoint_config(folder, name):
    return torch.load(folder / "checkpoints" / f"{name}.pt", weights_only=True)["config"]


@pytest.mark.usefixtures("data_in_memory")
def test_entrainement_final_applique_les_reglages_retenus(tmp_path, monkeypatch):
    paths = write_configs(tmp_path)
    with pytest.raises(SystemExit, match="lancez d'abord"):         # pas de recherche, pas d'entraînement
        train_final(monkeypatch, paths["vat_mlp"])
    search(monkeypatch, paths["vat_mlp"], FakeTraining())
    search(monkeypatch, paths["rpt_mlp"], FakeTraining())
    for name, experiment in (("vat_mlp", "vat_mlp"), ("rpt_mlp", "rpt_mlp")):
        train_final(monkeypatch, paths[name], "--seeds", 0, 1)
        for seed in (0, 1):
            config = checkpoint_config(tmp_path, f"{experiment}_eps2.0_seed{seed}")
            assert (config["lr"], config["lr_schedule"], config["optimizer"]) == (0.002, "step", "radam")
            assert (config["eps"], config["alpha"], config["xi"]) == (2.0, 2.0, 1e-4)
            assert config["model"]["noise_std"] == 0.0 and config["seed"] == seed
        manifest = json.loads((tmp_path / "results" / f"{name}_modeles.json").read_text(encoding="utf-8"))
        assert len(manifest) == 2 and all(e["recherche"]["optimizer"] == "radam" for e in manifest.values())

    # Un réglage de la config changé après la recherche : elle n'est plus valable.
    def new_batch(name, cfg):
        cfg["train"]["batch_size_ul"] = 32

    write_configs(tmp_path, change=new_batch)
    for name in ("vat_mlp", "rpt_mlp"):
        with pytest.raises(SystemExit, match="autres réglages"):
            train_final(monkeypatch, paths[name])


@pytest.mark.usefixtures("data_in_memory")
def test_recherche_par_graine(tmp_path, monkeypatch):
    def per_seed(name, cfg):
        cfg["train"]["eps_per_seed"] = True

    paths = write_configs(tmp_path, change=per_seed)
    search(monkeypatch, paths["vat_mlp"], FakeTraining(0.015))
    with pytest.raises(SystemExit, match="seed1.json absent"):      # contrôlé avant tout entraînement
        train_final(monkeypatch, paths["vat_mlp"], "--seeds", 0, 1)
    assert not list((tmp_path / "checkpoints").glob("*.pt"))
    search(monkeypatch, paths["vat_mlp"], FakeTraining(-0.015), "--seed", 1)
    train_final(monkeypatch, paths["vat_mlp"], "--seeds", 0, 1)
    assert checkpoint_config(tmp_path, "vat_mlp_eps2.0_seed0")["lr_schedule"] == "step"
    assert checkpoint_config(tmp_path, "vat_mlp_eps2.0_seed1")["lr_schedule"] == "linear"


def test_recherche_independante_du_test(tmp_path, monkeypatch):
    """Remplacer les images et les labels de test ne change aucun résultat de la recherche."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # égalité exacte : CPU
    x_train, y_train, _, _ = D.verify_data()

    def small(name, cfg):
        cfg["hpo"].update(etapes=[{"eps": [1.0, 2.0]}, {"optimizer": ["adam", "radam"]}],
                          n_updates=3, eval_every=3, image_every=None)

    results = []
    for seed in (0, 1):
        g = torch.Generator().manual_seed(seed)
        fake_x = torch.randint(0, 256, (100, 28, 28), dtype=torch.uint8, generator=g)
        fake_y = torch.randint(0, 10, (100,), generator=g)
        monkeypatch.setattr(D, "verify_data", lambda root=None, download=True, x=fake_x, y=fake_y:
                            (x_train, y_train, x, y))
        folder = tmp_path / str(seed)
        folder.mkdir()
        path = write_configs(folder, ("vat_mlp",), small)["vat_mlp"]
        monkeypatch.setattr(sys, "argv", ["hpo.py", "--config", str(path)])
        load_script("hpo").main()
        stages, networks = choice(folder, "vat_mlp")["etapes"], []
        for stage in stages:  # les chemins diffèrent d'un dossier à l'autre : comparer les poids
            for essai in stage["essais"]:
                networks += [torch.load(f, weights_only=True)["model"] for f in essai.pop("reseaux")]
        results.append((stages, networks))
    (stages_a, networks_a), (stages_b, networks_b) = results
    assert stages_a == stages_b and len(networks_a) == len(networks_b) > 0
    assert all(torch.equal(a[key], b[key]) for a, b in zip(networks_a, networks_b) for key in a)


def test_reseaux_de_la_recherche_relisibles(tmp_path, monkeypatch):
    """Chaque réseau gardé redonne exactement la mesure de validation enregistrée."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # égalité exacte : CPU

    def small(name, cfg):
        cfg["hpo"].update(etapes=[{"eps": [1.0, 2.0]}], n_updates=3, eval_every=3, image_every=None)

    path = write_configs(tmp_path, ("vat_cnn",), small)["vat_cnn"]
    monkeypatch.setattr(sys, "argv", ["hpo.py", "--config", str(path)])
    load_script("hpo").main()
    for essai in choice(tmp_path, "vat_cnn")["etapes"][0]["essais"]:
        assert len(essai["reseaux"]) == 5
        for fold, (file, ce) in enumerate(zip(essai["reseaux"], essai["ce_blocs"])):
            network = torch.load(file, weights_only=True)
            assert set(network) == {"model", "config", "step", "history"} and network["step"] == 3
            assert network["config"]["eps"] == essai["valeurs"]["eps"]
            model = build_model(**network["config"]["model"])
            model.load_state_dict(network["model"])
            data = D.load_data(seed=0, fold=fold, flatten=False)
            assert evaluate(model, data["x_val"], data["y_val"])["ce"] == ce


def test_reseau_d_un_entrainement_inacheve_refuse(tmp_path):
    torch.save({"model": {}, "config": {"n_updates": 10}, "step": 5, "history": []}, tmp_path / "p.pt")
    with pytest.raises(ValueError, match="arrêté au pas 5"):
        save_network(tmp_path / "p.pt", tmp_path / "reseau.pt")
    assert not (tmp_path / "reseau.pt").exists()


def test_essai_court_ecrit_a_part(tmp_path, monkeypatch):
    """--essai : mêmes scripts sur peu de pas, sans toucher aux dossiers de la vraie recherche."""
    paths = write_configs(tmp_path)
    for name in ("vat_mlp", "rpt_mlp"):  # RPT relit la recherche VAT du même essai
        fake = FakeTraining()
        search(monkeypatch, paths[name], fake, "--essai", 8)
        assert fake.calls and all(c["n_updates"] == 8 and c["checkpoint_every"] == 2 for c in fake.calls)
    train = load_script("train")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(paths["rpt_mlp"]), "--essai", "8",
                                      "--seeds", "0"])
    train.main()
    trial = tmp_path / "essai_8"
    assert checkpoint_config(trial, "rpt_mlp_eps2.0_seed0")["n_updates"] == 8
    assert (trial / "test" / "recherche" / "vat_mlp_seed0.json").exists()
    for real in ("results", "checkpoints", "optuna.db"):
        assert not (tmp_path / real).exists(), real
    # La vraie recherche reste possible ensuite, sans rien supprimer.
    search(monkeypatch, paths["vat_mlp"], FakeTraining())
    assert choice(tmp_path, "vat_mlp")["termine"]
    # Un essai d'une autre longueur ne relit pas celui-ci.
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(paths["vat_mlp"]), "--essai", "6"])
    with pytest.raises(SystemExit, match="absent"):
        train.main()


@pytest.mark.usefixtures("data_in_memory")
@pytest.mark.parametrize("schedule_gain, schedule, n_configs", [(0.015, "step", 31), (-0.015, "linear", 29)])
def test_recherche_vat_du_cnn(tmp_path, monkeypatch, schedule_gain, schedule, n_configs):
    path = write_configs(tmp_path, ("vat_cnn",))["vat_cnn"]
    fake = FakeTraining(schedule_gain)
    search(monkeypatch, path, fake)
    saved = choice(tmp_path, "vat_cnn")
    assert len(fake.calls) == 5 * n_configs
    # Montée progressive sans effet sur le score inventé : égalité, on reste sans.
    assert saved["reglages"] == {**BEST, "lr_schedule": schedule, "warmup_epochs": 0}
    assert [e["reglages"] for e in saved["etapes"]][6:8] == [["lr_schedule"], ["warmup_epochs"]]
