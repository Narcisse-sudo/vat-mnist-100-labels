"""Utilitaires : graines aléatoires, lecture des configs, logs."""

import copy
import hashlib
import json
import logging
import re
from pathlib import Path

import torch
import yaml

from vat_mnist import data as D
from vat_mnist.models import MODELS
from vat_mnist.train import DEFORMATIONS, METHODS, OPTIMIZERS, SCHEDULES

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
LOG_DATEFMT = "%H:%M:%S"

# Clés attendues dans chaque section d'un fichier de config.
CONFIG_KEYS = {
    "method": {"name", "alpha", "xi", "entmin_weight", "n_power"},
    "data": {"n_train", "n_labeled", "n_folds"},
    "model": {"name"},  # plus les clés propres au réseau : voir MODEL_KEYS
    "train": {"seeds", "eps", "eps_per_seed", "lr", "lr_schedule", "lr_decay", "decay_every",
              "n_updates", "decay_start",
              "optimizer", "warmup_epochs", "batch_size_l", "batch_size_ul", "log_every", "eval_every",
              "checkpoint_every", "image_every", "n_images"},
    "hpo": {"seed", "reprend", "etapes", "n_updates", "decay_start", "eval_every", "image_every"},
    "nested": {"seed", "eps_grid", "n_updates", "decay_start", "eval_every"},
    "paths": {"storage", "checkpoints", "logs", "results", "figures"},
}

# Clé facultative au niveau de la config, pour la baseline seulement : nom de la variante
# (sup_cnn_dropout2d...). Absente, le nom vient de la méthode et du réseau (experiment_name).
OPTIONAL_NAME = "experience"

# Réglages qu'une étape de recherche (hpo.etapes) peut faire varier, et leur section.
SEARCHABLE = {"eps": "train", "xi": "method", "alpha": "method", "n_power": "method",
              "noise_std": "model", "lr": "train", "lr_schedule": "train", "optimizer": "train",
              "warmup_epochs": "train", "dropout": "model", "dropout2d": "model"}

# Réglages facultatifs de la section train, pour la baseline seulement. Absents, ils
# n'apparaissent ni dans les signatures ni dans les points de reprise.
OPTIONAL_TRAIN = {"deformations"}

# Clés facultatives de la section model, par réseau, pour la baseline seulement. Absentes,
# elles n'apparaissent ni dans les signatures ni dans les points de reprise.
OPTIONAL_MODEL = {"cnn": {"dropout2d"}}

# Clés de la section model, selon le réseau (model.name). Un réseau absent d'ici
# accepte librement ses clés : elles sont passées telles quelles à son
# constructeur (models.build_model).
MODEL_KEYS = {"mlp": {"name", "layer_sizes", "noise_std", "dropout"},
              "cnn": {"name", "channels", "hidden_size", "noise_std", "dropout"}}

# Réglages sans effet sur le réseau obtenu : journaux, images et points de reprise.
NO_EFFECT_SETTINGS = {"log_every", "eval_every", "checkpoint_every", "image_every", "n_images"}


def load_config(path):
    """Lit un fichier de config et le contrôle : sections, clés, valeurs et étapes de recherche."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    name = cfg.get("method", {}).get("name")
    if name not in METHODS:
        raise ValueError(f"{path} : method.name = {name!r}, attendu une valeur de {METHODS}")
    semi = name != "baseline"

    expected = set(CONFIG_KEYS)
    if OPTIONAL_NAME in cfg:
        if semi:
            raise ValueError(f"{path} : la clé {OPTIONAL_NAME!r} n'est prévue que pour la baseline")
        if not (isinstance(cfg[OPTIONAL_NAME], str) and re.fullmatch(r"\w+", cfg[OPTIONAL_NAME])):
            raise ValueError(f"{path} : {OPTIONAL_NAME} = {cfg[OPTIONAL_NAME]!r}, attendu un nom "
                             "de lettres, chiffres et _ (il sert de nom de fichier)")
    if set(cfg) - {OPTIONAL_NAME} != expected:
        raise ValueError(f"{path} : sections {sorted(cfg)} au lieu de {sorted(expected)}")

    for section in expected:
        keys = set(CONFIG_KEYS[section])
        if section == "method":
            keys = {"name"} | ({"alpha", "xi"} if semi else set())
            keys |= {"entmin_weight"} if name == "vat_entmin" else set()
            keys |= {"n_power"} if name in ("vat", "vat_entmin") else set()
        if section == "model":
            model = cfg["model"].get("name")
            if model not in MODELS:
                raise ValueError(f"{path} : model.name = {model!r}, attendu une valeur de {MODELS}")
            keys = MODEL_KEYS.get(model, set(cfg["model"]) | {"name"})
        missing, unknown = keys - set(cfg[section]), set(cfg[section]) - keys
        if section == "train" and not semi:
            unknown -= OPTIONAL_TRAIN
        if section == "model" and not semi:
            unknown -= OPTIONAL_MODEL.get(cfg["model"]["name"], set())
        if missing or unknown:
            raise ValueError(f"{path} : section {section!r}, clés manquantes {sorted(missing)}, "
                             f"clés inconnues {sorted(unknown)}")

    n_power = cfg["method"].get("n_power", 1)
    if not (isinstance(n_power, int) and n_power >= 1):
        raise ValueError(f"{path} : method.n_power = {n_power!r}, attendu un entier d'au moins 1")
    fixed = {"n_train": D.N_TRAIN, "n_labeled": D.N_LABELED, "n_folds": D.N_FOLDS}
    if cfg["data"] != fixed:
        raise ValueError(f"{path} : data = {cfg['data']}, mais le découpage figé est {fixed}")
    if cfg["train"]["lr_schedule"] not in SCHEDULES:
        raise ValueError(f"{path} : train.lr_schedule = {cfg['train']['lr_schedule']!r}, "
                         f"attendu une valeur de {SCHEDULES}")
    if cfg["train"]["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"{path} : train.optimizer = {cfg['train']['optimizer']!r}, "
                         f"attendu une valeur de {tuple(OPTIMIZERS)}")
    if not _valid_value("warmup_epochs", cfg["train"]["warmup_epochs"]):
        raise ValueError(f"{path} : train.warmup_epochs = {cfg['train']['warmup_epochs']!r}, "
                         "attendu un entier positif ou nul")
    if "deformations" in cfg["train"]:
        _check_deformations(path, cfg["train"]["deformations"])
    if not semi and cfg["train"]["eps"] is not None:
        raise ValueError(f"{path} : la baseline n'a pas de ε (train.eps doit être null)")
    grid = cfg["nested"]["eps_grid"]
    if semi != bool(grid):
        raise ValueError(f"{path} : nested.eps_grid = {grid!r}, attendu "
                         + ("une liste de ε" if semi else "null pour la baseline"))
    _check_search(path, cfg)
    return cfg


def _check_deformations(path, amplitudes):
    """Contrôle train.deformations : les quatre amplitudes, positives ou nulles."""
    valid = (isinstance(amplitudes, dict) and set(amplitudes) == set(DEFORMATIONS)
             and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                     for v in amplitudes.values())
             and amplitudes["zoom"] < 1)
    if not valid:
        raise ValueError(f"{path} : train.deformations = {amplitudes!r}, attendu les amplitudes "
                         f"{DEFORMATIONS}, positives ou nulles (zoom inférieur à 1)")


def applicable(key, cfg):
    """Le réglage ``key`` agit-il sur la méthode et le réseau de cette config ?"""
    method = cfg["method"]["name"]
    if key in ("eps", "xi", "alpha"):
        return method != "baseline"
    if key == "n_power":
        return method in ("vat", "vat_entmin")
    if key in ("noise_std", "dropout", "dropout2d"):
        return key in cfg["model"]
    return key in SEARCHABLE


def _valid_value(key, value):
    if key == "lr_schedule":
        return value in SCHEDULES
    if key == "optimizer":
        return value in OPTIMIZERS
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False  # en YAML, écrire 1.0e-6 : « 1e-6 » serait lu comme un texte
    if key == "n_power":
        return isinstance(value, int) and value >= 1
    if key == "warmup_epochs":
        return isinstance(value, int) and value >= 0
    if key in ("dropout", "dropout2d"):
        return 0 <= value < 1
    return value >= 0 if key in ("alpha", "noise_std") else value > 0


def _check_search(path, cfg):
    """Contrôle la section hpo : étapes de recherche et réglages repris."""
    semi = cfg["method"]["name"] != "baseline"
    parent, stages = cfg["hpo"]["reprend"], cfg["hpo"]["etapes"]
    if parent is not None and not (semi and isinstance(parent, str)):
        raise ValueError(f"{path} : hpo.reprend = {parent!r}, attendu null, ou pour une méthode "
                         "semi-supervisée le nom d'un fichier de config VAT")
    if not (isinstance(stages, list) and stages and all(isinstance(s, dict) and s for s in stages)):
        raise ValueError(f"{path} : hpo.etapes attend une liste d'étapes « réglage: [valeurs] »")
    for stage in stages:
        for key, values in stage.items():
            if key not in SEARCHABLE or not applicable(key, cfg):
                raise ValueError(f"{path} : hpo.etapes, {key!r} ne se cherche pas avec la méthode "
                                 f"{cfg['method']['name']} et le réseau {cfg['model']['name']}")
            if not (isinstance(values, list) and values and all(_valid_value(key, v) for v in values)
                    and len(set(values)) == len(values)):
                raise ValueError(f"{path} : hpo.etapes, valeurs de {key!r} invalides ou répétées : {values!r}")
    if semi and "eps" not in stages[0]:
        raise ValueError(f"{path} : hpo.etapes doit commencer par une étape qui cherche eps")


# Noms des méthodes dans les noms d'expérience (sup_mlp, vatent_cnn...).
SHORT_NAMES = {"baseline": "sup", "rpt": "rpt", "vat": "vat", "vat_entmin": "vatent"}


def experiment_name(cfg):
    """Nom de l'expérience : méthode et réseau (``sup_mlp``, ``vatent_cnn``...).

    Sert à nommer les études Optuna et les points de reprise, pour que deux réseaux
    ne partagent jamais les mêmes résultats. La config porte le même nom. Une variante de
    la baseline porte le nom de sa clé facultative ``experience`` (``sup_cnn_dropout2d``).
    """
    if OPTIONAL_NAME in cfg:
        return cfg[OPTIONAL_NAME]
    return f"{SHORT_NAMES[cfg['method']['name']]}_{cfg['model'].get('name', 'mlp')}"


def run_signature(method, settings, **extra):
    """Tout ce qui détermine un résultat : méthode, réglages d'entraînement et données.

    Deux résultats ne sont réutilisables ou regroupables que s'ils ont la même signature.
    """
    kept = {k: v for k, v in settings.items() if k not in NO_EFFECT_SETTINGS}
    signature = {"method": method, **kept, **extra,
                 "donnees": D.md5_json(D.read_json(D.CHECKSUMS_FILE))}
    return json.loads(json.dumps(signature))  # forme relue d'un fichier JSON


def model_fingerprint(checkpoint_path):
    """Empreinte MD5 des poids d'un point de reprise."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model"]
    digest = hashlib.md5()
    for key in sorted(state):
        digest.update(key.encode("utf-8"))
        digest.update(state[key].cpu().numpy().tobytes())
    return digest.hexdigest()


def train_settings(cfg, stage="train"):
    """Arguments de ``train_run`` tirés de la config.

    ``stage`` : ``"train"`` (entraînement final), ``"hpo"`` ou ``"nested"``, dont les
    sections remplacent le nombre de pas et la fréquence des évaluations.
    """
    method, model, train = cfg["method"], cfg["model"], cfg["train"]
    settings = {
        "alpha": method.get("alpha", 1.0),
        "xi": method.get("xi", 1e-2),
        "entmin_weight": method.get("entmin_weight", 1.0),
        "n_power": method.get("n_power", 1),
        "model_config": dict(model),  # section model entière (voir models.build_model)
        "lr": train["lr"],
        "lr_schedule": train["lr_schedule"],
        "optimizer": train["optimizer"],
        "warmup_epochs": train["warmup_epochs"],
        "lr_decay": train["lr_decay"],
        "decay_every": train["decay_every"],
        "n_updates": train["n_updates"],
        "decay_start": train["decay_start"],
        "batch_size_l": train["batch_size_l"],
        "batch_size_ul": train["batch_size_ul"],
        "log_every": train["log_every"],
        "eval_every": train["eval_every"],
        "checkpoint_every": train["checkpoint_every"],
        "image_every": train["image_every"],
        "n_images": train["n_images"],
    }
    if train.get("deformations"):
        settings["deformations"] = dict(train["deformations"])
    if stage == "hpo":
        hpo = cfg["hpo"]
        settings.update(n_updates=hpo["n_updates"], decay_start=hpo["decay_start"],
                        eval_every=hpo["eval_every"], image_every=hpo["image_every"])
    elif stage == "nested":
        nested = cfg["nested"]
        settings.update(n_updates=nested["n_updates"], decay_start=nested["decay_start"],
                        eval_every=nested["eval_every"], image_every=None)
    elif stage != "train":
        raise ValueError(f"stage={stage!r} : attendu 'train', 'hpo' ou 'nested'")
    return settings


def trial_settings(cfg, n_updates):
    """Copie de la config pour un essai court, qui vérifie le déroulement avant un long calcul.

    Chaque entraînement (final, recherche, imbriquée) fait ``n_updates`` pas, avec
    des évaluations et des points de reprise rapprochés. Tout est écrit à part, dans
    ``results/essai_<n_updates>/`` : un essai ne touche jamais aux vrais résultats.
    """
    if n_updates < 1:
        raise ValueError(f"essai de {n_updates} pas : au moins 1 attendu")
    cfg = copy.deepcopy(cfg)
    every = max(1, n_updates // 4)
    for section in ("train", "hpo", "nested"):
        cfg[section].update(n_updates=n_updates, decay_start=None)
        for key in ("log_every", "eval_every", "checkpoint_every", "image_every"):
            if cfg[section].get(key) is not None:
                cfg[section][key] = min(cfg[section][key], every)
    base = Path(cfg["paths"]["results"]).parent / f"essai_{n_updates}"
    base.mkdir(parents=True, exist_ok=True)
    cfg["paths"] = {"storage": f"sqlite:///{(base / 'optuna.db').as_posix()}",
                    "checkpoints": (base / "checkpoints").as_posix(), "logs": (base / "logs").as_posix(),
                    "results": (base / "test").as_posix(), "figures": (base / "figures").as_posix()}
    return cfg


def setup_logging(level="INFO", log_file=None):
    """Messages à l'écran et, si ``log_file`` est donné, recopiés dans ce fichier."""
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level.upper(), format=LOG_FORMAT, datefmt=LOG_DATEFMT,
                        handlers=handlers, force=True)
