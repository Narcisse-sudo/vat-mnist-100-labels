"""Utilitaires : graines aléatoires, lecture des configs, logs."""

import logging
from pathlib import Path

import yaml

from vat_mnist import data as D
from vat_mnist.models import MODELS
from vat_mnist.train import METHODS

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
LOG_DATEFMT = "%H:%M:%S"

# Clés attendues dans chaque section d'un fichier de config.
CONFIG_KEYS = {
    "method": {"name", "alpha", "xi", "entmin_weight"},
    "data": {"n_train", "n_labeled", "n_folds"},
    "model": {"name"},  # plus les clés propres au réseau : voir MODEL_KEYS
    "train": {"seeds", "eps", "eps_per_seed", "lr", "lr_schedule", "lr_decay", "decay_every",
              "n_updates", "decay_start",
              "batch_size_l", "batch_size_ul", "log_every", "eval_every", "checkpoint_every",
              "snapshot_every", "image_every", "n_images"},
    "hpo": {"seed", "eps_grid", "n_updates", "decay_start", "eval_every", "image_every",
            "pruner_startup_trials", "pruner_warmup_folds"},
    "nested": {"seed", "eps_grid", "n_updates", "decay_start", "eval_every"},
    "paths": {"storage", "checkpoints", "logs", "results", "figures"},
}

# Clés de la section model, selon le réseau (model.name). Un réseau absent d'ici
# (ex. le CNN, tant qu'il n'y est pas ajouté) accepte librement ses clés : elles
# sont passées telles quelles à son constructeur (models.build_model).
MODEL_KEYS = {"mlp": {"name", "layer_sizes", "noise_std", "dropout"}}


def load_config(path):

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    name = cfg.get("method", {}).get("name")
    if name not in METHODS:
        raise ValueError(f"{path} : method.name = {name!r}, attendu une valeur de {METHODS}")
    semi = name != "baseline"

    
    expected = set(CONFIG_KEYS) - ({"hpo"} if not semi else set())
    if set(cfg) != expected:
        raise ValueError(f"{path} : sections {sorted(cfg)} au lieu de {sorted(expected)}")

 
    for section in expected:
        keys = set(CONFIG_KEYS[section])
        if section == "method":
            keys = {"name"} | ({"alpha", "xi"} if semi else set())
            keys |= {"entmin_weight"} if name == "vat_entmin" else set()
        if section == "model":
            model = cfg["model"].get("name")
            if model not in MODELS:
                raise ValueError(f"{path} : model.name = {model!r}, attendu une valeur de {MODELS}")
            keys = MODEL_KEYS.get(model, set(cfg["model"]) | {"name"})
        missing, unknown = keys - set(cfg[section]), set(cfg[section]) - keys
        if missing or unknown:
            raise ValueError(f"{path} : section {section!r}, clés manquantes {sorted(missing)}, "
                             f"clés inconnues {sorted(unknown)}")

   
    fixed = {"n_train": D.N_TRAIN, "n_labeled": D.N_LABELED, "n_folds": D.N_FOLDS}
    if cfg["data"] != fixed:
        raise ValueError(f"{path} : data = {cfg['data']}, mais le découpage figé est {fixed}")
    if cfg["train"]["lr_schedule"] not in ("linear", "step"):
        raise ValueError(f"{path} : train.lr_schedule = {cfg['train']['lr_schedule']!r}, attendu 'linear' ou 'step'")
    if not semi and cfg["train"]["eps"] is not None:
        raise ValueError(f"{path} : la baseline n'a pas de ε (train.eps doit être null)")
    grid = cfg["nested"]["eps_grid"]
    if semi != bool(grid):
        raise ValueError(f"{path} : nested.eps_grid = {grid!r}, attendu "
                         + ("une liste de ε" if semi else "null pour la baseline"))
    return cfg


def experiment_name(cfg):
    """Nom de l'expérience : la méthode, suivie du réseau s'il ne s'agit pas du MLP.

    Sert à nommer les études Optuna, les résultats et les points de reprise, pour
    que deux réseaux ne partagent jamais les mêmes résultats.

    Examples
    --------
    ``vat`` pour le MLP, ``vat_cnn`` pour un CNN.
    """
    method, model = cfg["method"]["name"], cfg["model"].get("name", "mlp")
    return method if model == "mlp" else f"{method}_{model}"


def train_settings(cfg, stage="train"):
  
    method, model, train = cfg["method"], cfg["model"], cfg["train"]
    settings = {
        "alpha": method.get("alpha", 1.0),
        "xi": method.get("xi", 1e-2),
        "entmin_weight": method.get("entmin_weight", 1.0),
        "model_config": dict(model),  # section model entière (voir models.build_model)
        "lr": train["lr"],
        "lr_schedule": train["lr_schedule"],
        "lr_decay": train["lr_decay"],
        "decay_every": train["decay_every"],
        "n_updates": train["n_updates"],
        "decay_start": train["decay_start"],
        "batch_size_l": train["batch_size_l"],
        "batch_size_ul": train["batch_size_ul"],
        "log_every": train["log_every"],
        "eval_every": train["eval_every"],
        "checkpoint_every": train["checkpoint_every"],
        "snapshot_every": train["snapshot_every"],
        "image_every": train["image_every"],
        "n_images": train["n_images"],
    }
    if stage == "hpo":
        hpo = cfg["hpo"]
  
        settings.update(n_updates=hpo["n_updates"], decay_start=hpo["decay_start"],
                        eval_every=hpo["eval_every"], image_every=hpo["image_every"],
                        snapshot_every=None)
    elif stage == "nested":
        nested = cfg["nested"]
        settings.update(n_updates=nested["n_updates"], decay_start=nested["decay_start"],
                        eval_every=nested["eval_every"], image_every=None, snapshot_every=None)
    elif stage != "train":
        raise ValueError(f"stage={stage!r} : attendu 'train', 'hpo' ou 'nested'")
    return settings


def setup_logging(level="INFO", log_file=None):
   
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
  
    logging.basicConfig(level=level.upper(), format=LOG_FORMAT, datefmt=LOG_DATEFMT,
                        handlers=handlers, force=True)
