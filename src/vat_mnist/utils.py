"""Utilitaires : graines aléatoires, lecture des configs, logs."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed):
    """Même graine pour Python, NumPy et PyTorch : un entraînement relancé donne le même résultat."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path):
    """Lit un fichier de configs/ ; le nom de l'expérience est celui du fichier (vat.yaml -> vat)."""
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config.setdefault("name", path.stem)
    return config


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
