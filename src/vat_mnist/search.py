"""Recherche des hyperparamètres par étapes : règles de choix et réglages retenus.

Les étapes sont écrites dans ``hpo.etapes``. Chacune essaie toutes les combinaisons
de ses valeurs, les réglages des étapes précédentes étant fixés à leur meilleure
valeur, et garde la combinaison de plus faible entropie croisée moyenne de
validation. ``hpo.reprend`` désigne une config VAT dont les réglages retenus (sauf
ε) sont repris avant la première étape.

Le fichier ``<paths.results>/recherche/<expérience>_seed<graine>.json`` contient
les essais et les réglages retenus. Il n'est relu que s'il correspond aux réglages
et aux données demandés.
"""

import copy
import itertools
import json
import math
from pathlib import Path

from vat_mnist.utils import (SEARCHABLE, applicable, experiment_name, load_config, run_signature,
                             train_settings)


class SearchError(ValueError):
    """Recherche absente, inachevée ou faite avec d'autres réglages."""


def apply_settings(cfg, values):
    """Copie de la config où les réglages ``values`` remplacent ceux du fichier."""
    cfg = copy.deepcopy(cfg)
    for key, value in values.items():
        cfg[SEARCHABLE[key]][key] = value
    return cfg


def current_values(cfg, stage):
    """Valeurs de la config pour les réglages d'une étape."""
    return {key: cfg[SEARCHABLE[key]][key] for key in stage}


def combinations(stage):
    """Toutes les combinaisons d'une étape, dans l'ordre de la grille."""
    return [dict(zip(stage, values)) for values in itertools.product(*stage.values())]


def select_best(results, current):
    """Meilleure combinaison d'une étape.

    ``results`` : liste ``(valeurs, entropie croisée)`` dans l'ordre de la grille.
    À égalité, la combinaison ``current`` (déjà en place) est gardée, sinon la
    première de la grille.
    """
    if not any(math.isfinite(score) for _, score in results):
        raise SearchError("aucun essai de l'étape n'a une entropie croisée finie")
    return min(results, key=lambda r: (r[1], r[0] != current))[0]


def on_grid_edge(stage, best):
    """Réglages numériques (au moins 3 valeurs) retenus au bord de leur grille."""
    return [key for key, values in stage.items()
            if len(values) >= 3 and all(isinstance(v, (int, float)) for v in values)
            and best[key] in (min(values), max(values))]


def search_signature(cfg, seed):
    """Tout ce qui détermine une recherche, réglages repris déjà appliqués."""
    base = apply_settings(cfg, {"eps": None})
    return run_signature(cfg["method"]["name"], train_settings(base, stage="hpo"), seed=seed,
                         etapes=cfg["hpo"]["etapes"])


def choice_path(cfg, seed):
    """Fichier des essais et des réglages retenus d'une recherche."""
    return Path(cfg["paths"]["results"]) / "recherche" / f"{experiment_name(cfg)}_seed{seed}.json"


def inherit(config_path, cfg, seed, adjust=None):
    """Applique les réglages repris d'une autre recherche (``hpo.reprend``).

    Renvoie ``(config, réglages repris)``. La config désignée est cherchée dans le
    même dossier ; sa recherche doit être terminée pour la même graine. ``adjust``
    transforme la config désignée comme la config demandée (essai court).
    """
    parent_name = cfg["hpo"]["reprend"]
    if parent_name is None:
        return cfg, {}
    parent_path = Path(config_path).parent / parent_name
    parent = load_config(parent_path)
    if adjust is not None:
        parent = adjust(parent)
    if parent["method"]["name"] != "vat" or parent["model"]["name"] != cfg["model"]["name"]:
        raise SearchError(f"{config_path} : hpo.reprend doit désigner une config VAT du réseau "
                          f"{cfg['model']['name']}, pas {parent_name}")
    _, retained = retained_config(parent_path, parent, seed, adjust)
    common = {k: v for k, v in retained.items() if k != "eps" and applicable(k, cfg)}
    return apply_settings(cfg, common), common


def load_search(config_path, cfg, seed, adjust=None):
    """Recherche terminée et conforme à la config : ``(config avec reprise, repris, contenu)``."""
    base, inherited = inherit(config_path, cfg, seed, adjust)
    path = choice_path(base, seed)
    command = f"scripts/hpo.py --config {config_path} --seed {seed}"
    if not path.exists():
        raise SearchError(f"{path} absent : lancez d'abord {command}")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["signature"] != search_signature(base, seed):
        raise SearchError(f"{path} vient d'une recherche faite avec d'autres réglages")
    if not saved["termine"]:
        raise SearchError(f"{path} : recherche inachevée, relancez {command}")
    return base, inherited, saved


def retained_config(config_path, cfg, seed, adjust=None):
    """Config avec tous les réglages retenus (repris et cherchés), et ces réglages."""
    base, inherited, saved = load_search(config_path, cfg, seed, adjust)
    return apply_settings(base, saved["reglages"]), {**inherited, **saved["reglages"]}


def save_choice(path, content):
    """Écriture atomique du fichier d'une recherche."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
