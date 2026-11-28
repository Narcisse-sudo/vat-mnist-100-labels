"""Déroulé d'une expérience, le même pour toutes les méthodes (baseline, VAT, CNN...).

Trois scénarios ; dans chacun, tous les réseaux sont enregistrés (torch.save) et les
courbes d'erreur sont dessinées. Le test n'est utilisé qu'à la toute fin (scripts/test.py).

1. sans_validation    : réglages de la config (ceux de l'article), appris sur les 100 labels.
2. validation_croisee : chaque valeur du réglage cherché (ex. vat.eps) est essayée sur les
                        5 blocs (80 labels appris, 20 en validation) ; on garde la valeur et
                        le nombre d'itérations de meilleure précision de validation moyenne,
                        puis on réapprend sur les 100 labels.
3. imbriquee          : validation croisée imbriquée. Pour chaque bloc « externe » k, on refait
                        le choix du 2 sur les 4 autres blocs seulement (60 appris, 20 en
                        validation), on apprend sur leurs 80 labels avec ce choix, et on mesure
                        sur le bloc k, qui n'a servi à aucun choix. La moyenne sur les k estime
                        honnêtement ce que vaut la méthode « choisir sur la validation ».

Fichiers produits pour une expérience <nom> (le nom du fichier de configs/) :
    results/<nom>_validation.csv            scénario 2 : précision de validation par (valeur, bloc, itération)
    results/<nom>_choix.json                scénario 2 : réglage retenu et tableau des moyennes
    results/<nom>_imbriquee_validation.csv  scénario 3 : idem, avec le bloc externe
    results/<nom>_imbriquee.json            scénario 3 : choix et score de chaque bloc externe
    results/<nom>.csv                       précision de test de chaque réseau (evaluate.py)
    results/checkpoints/<nom>/<scénario>/   les réseaux (ignorés par git)
    results/figures/<nom>/<scénario>/       les courbes
"""

import copy
import csv
import json
import statistics
from pathlib import Path

import torch
import yaml

from vat_mnist.data import REPO, load_data, load_folds
from vat_mnist.evaluate import FIGURES_DIR, RESULTS_DIR, plot_curves, plot_validation
from vat_mnist.train import save_checkpoint, train

CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
VALIDATION_COLUMNS = ["experience", "bloc_externe", "parametre", "valeur", "bloc", "iteration",
                      "precision_train", "precision_val", "checkpoint"]


# ---------------- Données ----------------

def data_for(config, seed, val_fold=None, excluded_folds=(), include_test=False):
    """Données d'un entraînement, à partir des blocs de la graine `seed`.

    val_fold       : bloc mis en validation (None : pas de validation) ;
    excluded_folds : blocs mis complètement de côté (ni appris, ni dans le lot non étiqueté),
                     pour la validation croisée imbriquée.
    Format du réseau : vecteurs de 784 pour le MLP, images (1, 28, 28) sinon.
    """
    flatten = config["model"]["name"] == "mlp"
    d = load_data(seed=seed, flatten=flatten, include_test=include_test)
    folds = load_folds(seed)
    excluded = torch.cat([folds[k] for k in excluded_folds]) if excluded_folds else torch.tensor([], dtype=torch.long)
    val = folds[val_fold] if val_fold is not None else torch.tensor([], dtype=torch.long)
    held_out = torch.cat([excluded, val])

    in_val = torch.isin(d["idx_l"], val)
    keep_l = ~torch.isin(d["idx_l"], held_out)
    keep_ul = ~torch.isin(d["idx_ul"], held_out)
    out = {"x_l": d["x_l"][keep_l], "y_l": d["y_l"][keep_l], "idx_l": d["idx_l"][keep_l],
           "x_ul": d["x_ul"][keep_ul], "idx_ul": d["idx_ul"][keep_ul]}
    if val_fold is not None:
        out.update(x_val=d["x_l"][in_val], y_val=d["y_l"][in_val], idx_val=d["idx_l"][in_val])
    if include_test:
        out.update(x_test=d["x_test"], y_test=d["y_test"])
    return out


# ---------------- Réglages ----------------

def set_param(config, param, value):
    """Copie de la config où le réglage `param` (ex. "vat.eps") vaut `value`."""
    config = copy.deepcopy(config)
    if not param:
        return config
    *sections, key = param.split(".")
    target = config
    for section in sections:
        target = target[section]
    if key not in target:
        raise KeyError(f"réglage {param!r} absent de la config")
    target[key] = value
    return config


def get_param(config, param):
    """Valeur du réglage `param` (ex. "vat.eps") dans la config ; None s'il n'y a pas de réglage."""
    if not param:
        return None
    target = config
    for key in param.split("."):
        target = target[key]
    return target


def value_label(value):
    return "" if value is None else str(value)


def _relative(path):
    """Chemin écrit dans les tableaux : relatif au dépôt (results/checkpoints/...), le même chez tous."""
    if not path:
        return ""
    try:
        return Path(path).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _as_number(text):
    try:
        return float(text)
    except ValueError:
        return 0.0


# ---------------- Chemins ----------------

def checkpoint_dir(name, scenario):
    return CHECKPOINTS_DIR / name / scenario


def figure_dir(name, scenario):
    return FIGURES_DIR / name / scenario


def final_path(name, scenario, model_name):
    return checkpoint_dir(name, scenario) / "final" / f"{model_name}.pt"


def validation_path(name, nested=False):
    return RESULTS_DIR / f"{name}{'_imbriquee' if nested else ''}_validation.csv"


def choice_path(name):
    return RESULTS_DIR / f"{name}_choix.json"


def nested_path(name):
    return RESULTS_DIR / f"{name}_imbriquee.json"


def write_json(path, content):
    Path(path).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read_choice(name):
    path = choice_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} absent : lancer d'abord scripts/search.py")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------- Tableau de validation ----------------

def read_validation(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_validation(rows, path):
    """Ajoute des lignes au tableau de validation (créé au premier appel)."""
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=VALIDATION_COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def summarize_validation(rows, folds):
    """Précision de validation moyenne (et écart-type) sur les blocs, par (valeur, itération).

    Seuls les points où le réseau est enregistré et mesurés sur tous les blocs demandés
    sont gardés : on ne peut choisir qu'un réseau qui existe.
    """
    groups = {}
    for r in rows:
        if int(r["bloc"]) in folds and r.get("checkpoint", "x"):
            groups.setdefault((r["valeur"], int(r["iteration"])), {})[int(r["bloc"])] = float(r["precision_val"])
    table = []
    for (value, iteration), by_fold in groups.items():
        if set(by_fold) == set(folds):
            acc = list(by_fold.values())
            table.append({"valeur": value, "iteration": iteration, "precision_val_moyenne": statistics.mean(acc),
                          "precision_val_ecart_type": statistics.stdev(acc) if len(acc) > 1 else 0.0})
    return sorted(table, key=lambda r: (_as_number(r["valeur"]), r["iteration"]))


def best_choice(table):
    """Meilleure précision moyenne ; à égalité, le moins d'itérations (puis l'ordre du tableau)."""
    if not table:
        raise ValueError("aucun réglage mesuré sur tous les blocs : la recherche n'est pas finie")
    return max(table, key=lambda r: (r["precision_val_moyenne"], -r["iteration"]))


# ---------------- Les étapes ----------------

def run_search(config, scenario, seed, folds, values, iterations, every, outer_fold=None,
               device="cpu", log=print):
    """Validation croisée sur `folds` (le bloc externe éventuel est mis de côté).

    Chaque apprentissage enregistre ses réseaux et ses courbes ; les apprentissages déjà
    présents dans le tableau de validation ne sont pas refaits (reprise possible).
    Renvoie (tableau des moyennes, meilleur choix avec sa valeur d'origine).
    """
    name, param = config["name"], config["search"].get("param")
    nested = outer_fold is not None
    out = validation_path(name, nested)
    sub = f"bloc_externe_{outer_fold}" if nested else ""
    outer = "" if not nested else str(outer_fold)
    done = {(r["bloc_externe"], r["valeur"], int(r["bloc"]))
            for r in read_validation(out) if int(r["iteration"]) == iterations}

    for value in values:
        run_config = set_param(config, param, value)
        label = f"valeur_{value}" if param else "sans_reglage"
        for fold in folds:
            where = f"{'bloc externe ' + outer + ', ' if nested else ''}{param or 'sans réglage'}={value}, bloc {fold}"
            if (outer, value_label(value), fold) in done:
                log(f"\n{where} : déjà fait, ignoré")
                continue
            data = data_for(config, seed, val_fold=fold, excluded_folds=[outer_fold] if nested else [])
            log(f"\n{where} : {len(data['y_l'])} labels appris, {len(data['y_val'])} en validation")
            _, history = train(run_config, data, seed, device, iterations=iterations, checkpoint_every=every,
                               save_dir=checkpoint_dir(name, scenario) / sub / "recherche" / label / f"bloc_{fold}",
                               log=log)
            plot_curves(history, figure_dir(name, scenario) / sub / "recherche" / f"{label}_bloc_{fold}.png",
                        title=f"{name} - {where}")
            append_validation([{"experience": name, "bloc_externe": outer, "parametre": param or "",
                                "valeur": value_label(value), "bloc": fold, "iteration": h["iteration"],
                                "precision_train": round(h["precision_train"], 4),
                                "precision_val": round(h["precision_val"], 4), "checkpoint": _relative(h.get("checkpoint", ""))}
                               for h in history], out)

    rows = [r for r in read_validation(out) if r["bloc_externe"] == outer]
    table = summarize_validation(rows, folds)
    plot_validation(table, figure_dir(name, scenario) / sub / "validation_moyenne.png", param,
                    title=f"{name} - validation croisée{' (bloc externe ' + outer + ')' if nested else ''}")
    best = dict(best_choice(table))
    best["valeur_brute"] = next((v for v in values if value_label(v) == best["valeur"]),
                                yaml.safe_load(best["valeur"]) if best["valeur"] else None)  # "5.0" -> 5.0
    return table, best


def train_final(config, scenario, model_name, seed, iterations, data, device="cpu", log=print, **info):
    """Apprend un réseau, l'enregistre (avec ses infos) et dessine ses courbes."""
    name = config["name"]
    model, history = train(config, data, seed, device, iterations=iterations, log=log)
    path = final_path(name, scenario, model_name)
    save_checkpoint(path, model, config, seed=seed, iteration=history[-1]["iteration"], scenario=scenario,
                    model_name=model_name, **info)
    plot_curves(history, figure_dir(name, scenario) / "final" / f"{model_name}.png",
                title=f"{name} - {scenario} - {model_name}")
    log(f"Réseau enregistré : {path}")
    return model, history
