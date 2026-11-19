"""Chargement de MNIST et séparation labellisé / non labellisé / validation.

- validation : 1 000 images fixes  ;
- labellisé : 100 images, 10 par classe  ;
- non labellisé : toutes les images d'entraînement hors validation (59 000).
"""

from pathlib import Path
import torch
from torchvision.datasets import MNIST

ROOT = Path(__file__).resolve().parents[2] / "data"


def load_mnist(n_labeled=100, n_val=1000, seed=0, val_seed=12345, flatten=True):
    if n_labeled % 10 != 0:
        raise ValueError(f"n_labeled={n_labeled} doit être un multiple de 10 (tirage équilibré)")
    train = MNIST(ROOT, train=True, download=True)
    test = MNIST(ROOT, train=False, download=True)
    x, y = train.data.float() / 255, train.targets
    x_test, y_test = test.data.float() / 255, test.targets
    if flatten:  # vecteurs de 784 pour le MLP, sinon (1, 28, 28) pour un CNN
        x, x_test = x.flatten(1), x_test.flatten(1)
    else:
        x, x_test = x.unsqueeze(1), x_test.unsqueeze(1)

    # Validation fixe
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(val_seed))
    val, rest = perm[:n_val], perm[n_val:]

    # 100 labels 10 par classe parmi le reste
    g = torch.Generator().manual_seed(seed)
    labeled = []
    for c in range(10):
        idx_c = rest[y[rest] == c]
        labeled.append(idx_c[torch.randperm(len(idx_c), generator=g)[: n_labeled // 10]])
    labeled = torch.cat(labeled)

    return {
        "x_l": x[labeled], "y_l": y[labeled],
        "x_ul": x[rest],  # non labellisé (contient aussi les 100 labellisés)
        "x_val": x[val], "y_val": y[val],
        "x_test": x_test, "y_test": y_test,
    }


def infinite_batches(*tensors, batch_size, seed=0):
    """Mini-lots aléatoires sans fin """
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


if __name__ == "__main__":
    d = load_mnist()
    for k, v in d.items():
        print(k, tuple(v.shape))
    print("labels par classe :", torch.bincount(d["y_l"]).tolist())
