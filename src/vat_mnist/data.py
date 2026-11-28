"""Données du sujet : MNIST, 40 000 images d'apprentissage, 100 labels, test officiel.

- apprentissage : les 40 000 premières images du jeu d'entraînement officiel (aucun tirage) ;
- labels : 100 (10 par chiffre, tirés au hasard dans chaque chiffre), répartis en
  5 blocs de 20 pour la validation croisée (configs/splits.json) ; graine 0 : sélection
  officielle, graines 1 à 4 : répétitions ;
- non labellisé : les 40 000 images, moins celles du bloc de validation ;
- test : les 10 000 images officielles, renvoyées uniquement sur demande.

Les fichiers téléchargés, les jeux construits et les blocs sont contrôlés par leurs
empreintes MD5 (configs/data_checksums.json) à chaque chargement.
"""

import hashlib
import json
import logging
from pathlib import Path

import torch
from torchvision.datasets import MNIST

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data"
SPLITS_FILE = REPO / "configs" / "splits.json"
CHECKSUMS_FILE = REPO / "configs" / "data_checksums.json"

logger = logging.getLogger(__name__)

N_TRAIN = 40_000
N_LABELED = 100
N_FOLDS = 5
RAW_FILES = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)


def md5_file(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def md5_tensors(images, labels):
    """Empreinte d'un jeu : pixels (uint8) puis labels (entiers 64 bits petit-boutistes)."""
    h = hashlib.md5()
    h.update(images.contiguous().numpy().tobytes())
    h.update(labels.contiguous().numpy().astype("<i8").tobytes())
    return h.hexdigest()


def md5_json(obj):
    """Empreinte d'un contenu JSON, indépendante de la mise en forme du fichier."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_mnist(root=ROOT, download=True):
    """Renvoie (x_train, y_train, x_test, y_test) en uint8, sans aucun contrôle."""
    train = MNIST(root, train=True, download=download)
    test = MNIST(root, train=False, download=download)
    return train.data[:N_TRAIN], train.targets[:N_TRAIN], test.data, test.targets


def compute_checksums(root=ROOT, download=True):
    """Empreintes des fichiers bruts et des deux jeux construits."""
    x_train, y_train, x_test, y_test = read_mnist(root, download)
    raw = Path(root) / "MNIST" / "raw"
    checksums = {
        "fichiers": {name: md5_file(raw / name) for name in RAW_FILES},
        "jeux": {
            "apprentissage": md5_tensors(x_train, y_train),
            "test": md5_tensors(x_test, y_test),
        },
    }
    return checksums, (x_train, y_train, x_test, y_test)


def _check(name, found, expected):
    if found != expected:
        raise ValueError(
            f"Empreinte MD5 différente pour {name} : {found} au lieu de {expected}. "
            "Les données ne sont pas celles de l'équipe."
        )


def verify_data(root=ROOT, download=True):
    """Contrôle toutes les empreintes et renvoie les tenseurs si tout concorde."""
    expected = read_json(CHECKSUMS_FILE)
    found, tensors = compute_checksums(root, download)
    for group in ("fichiers", "jeux"):
        for name, value in expected[group].items():
            _check(name, found[group][name], value)
    _check(SPLITS_FILE.name, md5_json(read_json(SPLITS_FILE)), expected["blocs"])
    return tensors


def load_folds(seed=0):
    """Les 5 blocs de 20 indices labellisés d'une graine (2 images par chiffre et par bloc)."""
    splits = read_json(SPLITS_FILE)["graines"]
    if str(seed) not in splits:
        raise ValueError(f"graine {seed} absente de {SPLITS_FILE.name} : graines {sorted(splits)}")
    return [torch.tensor(fold) for fold in splits[str(seed)]]


def load_data(
    seed=0,
    fold=None,
    flatten=True,
    standardize=False,
    include_test=False,
    root=ROOT,
    download=True,
    exclude=(),
):
    """Données d'un entraînement.

    fold=None : les 100 labels servent à apprendre (entraînement final).
    fold=k    : 80 labels pour apprendre, les 20 du bloc k pour valider ; les images
                du bloc k sont aussi retirées du lot non labellisé.
    exclude   : blocs mis complètement de côté (ni labels, ni lot non labellisé, ni
                validation), pour la validation croisée imbriquée.

    Les labels du lot non labellisé ne sont jamais renvoyés. Le test n'est renvoyé
    que si include_test=True. Pixels dans [0, 1] ; avec standardize=True, moyenne et
    écart-type sont calculés sur les seules images d'apprentissage.
    """
    if fold is not None and fold not in range(N_FOLDS):
        raise ValueError(f"fold={fold} : attendu None ou 0 à {N_FOLDS - 1}")
    exclude = sorted(set(exclude))
    if any(k not in range(N_FOLDS) for k in exclude) or fold in exclude:
        raise ValueError(f"exclude={exclude} : blocs de 0 à {N_FOLDS - 1}, différents de fold={fold}")
    x_train, y_train, x_test, y_test = verify_data(root, download)
    folds = load_folds(seed)

    held_out = exclude + ([fold] if fold is not None else [])
    idx_l = torch.cat([f for k, f in enumerate(folds) if k not in held_out])
    unlabeled = torch.ones(N_TRAIN, dtype=torch.bool)
    for k in held_out:
        unlabeled[folds[k]] = False
    idx_ul = unlabeled.nonzero().squeeze(1)

    x = x_train.float() / 255
    mean, std = None, None
    if standardize:
        mean, std = x[idx_ul].mean(), x[idx_ul].std()

    def prepare(images):
        if standardize:
            images = (images - mean) / std
        # vecteurs de 784 pour le MLP, sinon (1, 28, 28) pour un CNN
        return images.flatten(1) if flatten else images.unsqueeze(1)

    data = {
        "x_l": prepare(x[idx_l]), "y_l": y_train[idx_l], "idx_l": idx_l,
        "x_ul": prepare(x[idx_ul]), "idx_ul": idx_ul,
    }
    if fold is not None:
        idx_val = folds[fold]
        data.update(x_val=prepare(x[idx_val]), y_val=y_train[idx_val], idx_val=idx_val)
    if include_test:
        data.update(x_test=prepare(x_test.float() / 255), y_test=y_test)
    if standardize:
        data.update(mean=mean, std=std)
    logger.debug(
        "Données graine %d, bloc %s, blocs exclus %s : %d labels, %d non labellisées, %d de validation, %s",
        seed, fold, exclude, len(data["x_l"]), len(data["x_ul"]), len(data.get("x_val", [])),
        f"{len(data['x_test'])} de test" if include_test else "test non chargé",
    )
    return data


def infinite_batches(*tensors, batch_size, seed):
    """Mini-lots aléatoires sans fin (un reste incomplet est ignoré à chaque mélange)."""
    n = len(tensors[0])
    if batch_size > n:
        raise ValueError(f"batch_size={batch_size} > {n} exemples : aucun mini-lot possible")
    return _batches(tensors, n, batch_size, seed)


def _batches(tensors, n, batch_size, seed):
    g = torch.Generator().manual_seed(seed)
    while True:
        perm = torch.randperm(n, generator=g)
        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i : i + batch_size]
            yield tuple(t[idx] for t in tensors)
