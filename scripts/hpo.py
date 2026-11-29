"""Recherche des hyperparamètres par étapes, par validation croisée sur les 100 labels.

Les étapes de ``hpo.etapes`` sont faites l'une après l'autre (on ne croise pas
tout). Chaque essai (trial) Optuna est une combinaison de l'étape : un
entraînement par bloc, puis l'entropie croisée de validation moyenne sur les
blocs, au dernier pas. La combinaison de plus faible moyenne est gardée pour la
suite. Une configuration déjà évaluée à une étape précédente est reprise sans
nouvel entraînement. Les réglages retenus sont écrits dans
``<paths.results>/recherche/``, lus ensuite par ``scripts/train.py``. Chaque réseau
entraîné est gardé dans ``<paths.checkpoints>/hpo/reseaux/``, et son fichier est
cité dans le résultat de l'essai. Le test officiel n'est pas utilisé.

Une session coupée reprend au dernier point enregistré en relançant la commande.

Exemples :
    uv run python scripts/hpo.py --config configs/vat_cnn.yaml
    uv run python scripts/hpo.py --config configs/rpt_cnn.yaml    # après vat_cnn, dont les réglages sont repris
    uv run python scripts/hpo.py --config configs/vat_cnn.yaml --essai 200   # essai court, écrit à part
"""

import argparse
import json
import logging
import math
from pathlib import Path

import optuna
import torch

from vat_mnist import data as D
from vat_mnist import search as S
from vat_mnist import visualize as V
from vat_mnist.data import md5_json
from vat_mnist.models import flat_input
from vat_mnist.train import save_network, train_run
from vat_mnist.utils import (experiment_name, load_config, run_signature, setup_logging,
                             train_settings, trial_settings)

logger = logging.getLogger("hpo")

FINISHED = (optuna.trial.TrialState.COMPLETE,)
RESULT_ATTRS = ("ce_folds", "err_folds", "err_mean", "curves", "reseaux")


def describe(values):
    """Libellé d'une combinaison : ``ε = 2.0``, ``optimizer = adam, lr = 0.001``."""
    return ", ".join(f"{'ε' if k == 'eps' else k} = {v}" for k, v in values.items())


def tag(values):
    """Nom d'une combinaison pour les fichiers et les journaux."""
    return "_".join(f"{k}={v}" for k, v in values.items())


class HypOpt:
    """Objectif Optuna d'une étape : entropie croisée de validation moyenne sur les blocs.

    Parameters
    ----------
    cfg : dict
        Config avec les réglages repris et ceux retenus aux étapes précédentes.
    stage : dict
        ``{réglage: [valeurs]}`` de l'étape.
    number : int
        Numéro de l'étape, à partir de 1.
    cache : dict
        Résultats des configurations déjà évaluées aux étapes précédentes.
    device : str
        Machine de calcul : ``"cpu"`` ou ``"cuda"``.
    """

    def __init__(self, cfg, stage, number, cache, device):
        self.cfg, self.stage, self.number, self.cache = cfg, stage, number, cache
        self.method = cfg["method"]["name"]
        self.experiment = experiment_name(cfg)
        self.seed = cfg["hpo"]["seed"]
        self.device = device
        paths = cfg["paths"]
        self.checkpoints = Path(paths["checkpoints"]) / "hpo"
        self.status_dir = Path(paths["results"]) / "statut"  # statut en direct (vat_mnist.statut)
        self.log_root = (Path(paths["logs"]) / "hpo" / self.experiment / f"seed{self.seed}"
                         / f"etape{number}_{'_'.join(stage)}")

    def objective(self, trial):
        """Évalue la combinaison proposée par Optuna sur les 5 blocs.

        Parameters
        ----------
        trial : optuna.Trial
            Essai en cours ; il fournit la combinaison et reçoit les résultats par bloc.

        Returns
        -------
        float
            Entropie croisée de validation moyenne (``inf`` si l'apprentissage a divergé).
        """
        values = {key: trial.suggest_categorical(key, grid) for key, grid in self.stage.items()}
        cfg = S.apply_settings(self.cfg, values)
        settings = train_settings(cfg, stage="hpo")  # réglages de la config (section hpo pour les pas)
        eps = cfg["train"]["eps"]
        key = md5_json(run_signature(self.method, settings, seed=self.seed, eps=eps))
        trial.set_user_attr("cle", key)

        if key in self.cache:  # même configuration qu'à une étape précédente
            done = self.cache[key]
            for name in RESULT_ATTRS:
                trial.set_user_attr(name, done[name])
            trial.set_user_attr("repris_de", done["etude"])
            logger.info("Essai %d | %s : configuration déjà évaluée (%s), résultat repris",
                        trial.number, describe(values), done["etude"])
            return done["ce"]

        logger.info("===== Essai %d | %s | %s =====", trial.number, self.experiment, describe(values))
        ces, errs, curves, checkpoints, networks = [], [], [], [], []
        for k in range(D.N_FOLDS):
            # a. Données du bloc k : 80 labels pour apprendre, 20 pour valider.
            data = D.load_data(seed=self.seed, fold=k, flatten=flat_input(settings["model_config"]["name"]))

            # b. Entraînement, avec un dossier TensorBoard par (combinaison, bloc) et un point
            #    de reprise : une session coupée reprend au dernier point enregistré.
            checkpoint = self.checkpoints / f"{self.experiment}_{key[:10]}_bloc{k}.pt"
            checkpoints.append(checkpoint)
            _, history = train_run(
                data,
                self.method,
                seed=self.seed,
                eps=eps,
                log_dir=self.log_root / tag(values) / f"fold{k}",
                device=self.device,
                status_dir=self.status_dir,
                run_name=f"{self.experiment}_recherche_seed{self.seed}_etape{self.number}_{tag(values)}_bloc{k}",
                stage="recherche",
                checkpoint_path=checkpoint,
                **settings,
            )

            # c. Réseau du bloc gardé avec ses réglages.
            network = save_network(checkpoint, self.checkpoints / "reseaux" / checkpoint.name)
            networks.append(network.as_posix())

            last = history[-1]
            ces.append(last["ce"])
            errs.append(last["err"])
            curves.append(history)
            trial.set_user_attr("curves", curves)
            logger.info("Essai %d, bloc %d : val ce = %.4f | val err = %.2f",
                        trial.number, k, last["ce"], last["err"])

        # Détail par bloc, conservé dans la base Optuna.
        trial.set_user_attr("ce_folds", ces)
        trial.set_user_attr("err_folds", errs)
        trial.set_user_attr("err_mean", sum(errs) / len(errs))
        trial.set_user_attr("reseaux", networks)
        for checkpoint in checkpoints:  # essai terminé, réseaux gardés : la reprise ne sert plus
            checkpoint.unlink(missing_ok=True)

        # Objectif à minimiser.
        ce = sum(ces) / len(ces)
        return ce if math.isfinite(ce) else float("inf")


def open_study(storage, name, signature):
    """Crée ou reprend l'étude d'une étape ; refuse une étude faite avec d'autres réglages."""
    study = optuna.create_study(
        study_name=name,
        storage=storage,
        pruner=optuna.pruners.NopPruner(),  # chaque essai est évalué sur les 5 blocs, sans arrêt anticipé
        direction="minimize",
        load_if_exists=True,
    )
    signature = json.loads(json.dumps(signature))
    stored = study.user_attrs.get("signature")
    if stored is None and not study.trials:
        study.set_user_attr("signature", signature)
    elif stored != signature:
        raise S.SearchError(
            f"étude {name!r} faite avec d'autres réglages : ses résultats ne sont pas "
            "réutilisables. Changez paths.storage ou supprimez cette étude."
        )
    return study


def finished_trials(study, stage):
    """Essais terminés de l'étude, repérés par leurs valeurs : ``{(valeurs...): essai}``."""
    return {tuple(t.params[k] for k in stage): t for t in study.trials if t.state in FINISHED}


def queue_missing(study, stage):
    """Met en file d'attente les combinaisons de l'étape qui restent à évaluer.

    Les essais restés « en cours » (session coupée pendant un entraînement) sont
    marqués comme échoués, et leur combinaison est refaite. Les combinaisons déjà
    en file d'attente ne sont pas ajoutées une seconde fois.

    Parameters
    ----------
    study : optuna.Study
        Étude de l'étape, créée ou reprise par ``open_study``.
    stage : dict
        ``{réglage: [valeurs]}`` de l'étape.

    Returns
    -------
    int
        Nombre d'essais à lancer ; 0 si l'étape est finie.
    """
    # Essais interrompus
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
            logger.warning("Essai %d interrompu (%s) : marqué comme échoué, il sera refait",
                           t.number, describe(t.params))

    done = set(finished_trials(study, stage))
    queued = {
        tuple(t.system_attrs["fixed_params"][k] for k in stage)
        for t in study.trials
        if t.state == optuna.trial.TrialState.WAITING
    }
    for values in S.combinations(stage):
        combination = tuple(values.values())
        if combination not in done and combination not in queued:
            study.enqueue_trial(values)
            queued.add(combination)
    return len(queued)


def save_validation_curves(study, stage, path, title=None):
    """Figure des courbes de validation moyennes sur les blocs, une par combinaison.

    Parameters
    ----------
    study : optuna.Study
        Étude de l'étape ; seuls les essais terminés qui ont enregistré leurs
        courbes (``user_attrs["curves"]``) sont tracés.
    stage : dict
        ``{réglage: [valeurs]}`` de l'étape ; les courbes suivent l'ordre de la grille.
    path : pathlib.Path
        Fichier PNG à écrire.
    title : str, optional
        Titre de la figure.

    Returns
    -------
    pathlib.Path or None
        Le fichier écrit, ou None si aucun essai n'a de courbes.
    """
    trials = finished_trials(study, stage)
    curves = {}
    for values in S.combinations(stage):
        trial = trials.get(tuple(values.values()))
        if trial is not None and trial.user_attrs.get("curves"):
            curves[describe(values)] = trial.user_attrs["curves"]
    if not curves:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    V.cv_curves_figure(curves, title).savefig(path, dpi=130)
    return path


def run_search(config_path, cfg, device, adjust=None):
    """Fait (ou reprend) toutes les étapes et renvoie le contenu du fichier de la recherche."""
    seed, paths = cfg["hpo"]["seed"], cfg["paths"]
    experiment = experiment_name(cfg)
    base, inherited = S.inherit(config_path, cfg, seed, adjust)
    if inherited:
        logger.info("Réglages repris de %s : %s", base["hpo"]["reprend"], describe(inherited))
    signature = S.search_signature(base, seed)
    path = S.choice_path(base, seed)
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))["signature"] != signature:
        raise S.SearchError(f"{path} vient d'une recherche faite avec d'autres réglages : changez "
                            "paths.results ou supprimez ce fichier.")

    stages = base["hpo"]["etapes"]
    retained, cache, report = {}, {}, []
    for number, stage in enumerate(stages, 1):
        name = f"{experiment}_seed{seed}_etape{number}_{'_'.join(stage)}"
        stage_cfg = S.apply_settings(base, retained)
        study = open_study(paths["storage"], name,
                           {"recherche": signature, "avant": retained, "grille": stage})
        n_todo = queue_missing(study, stage)
        n_total = len(S.combinations(stage))
        logger.info("===== Étape %d/%d : %s | %d combinaisons, %d à évaluer =====",
                    number, len(stages), ", ".join(stage), n_total, n_todo)
        if n_todo > 0:
            study.optimize(HypOpt(stage_cfg, stage, number, cache, device).objective, n_trials=n_todo)

        # Résultats de l'étape, dans l'ordre de la grille, et choix.
        trials = finished_trials(study, stage)
        done = [(values, trials[tuple(values.values())]) for values in S.combinations(stage)]
        best = S.select_best([(values, t.value) for values, t in done],
                             S.current_values(stage_cfg, stage))
        edge = S.on_grid_edge(stage, best)
        retained.update(best)
        for _, t in done:
            cache.setdefault(t.user_attrs["cle"], {
                "ce": t.value, "etude": name, **{a: t.user_attrs[a] for a in RESULT_ATTRS}})

        logger.info("Résultats de l'étape %d :", number)
        logger.info(f"{'combinaison':>40} | {'ce moyenne':>10} | {'err moyenne':>11}")
        for values, t in done:
            mark = " ← retenu" if values == best else ""
            logger.info(f"{describe(values):>40} | {t.value:>10.4f} | {t.user_attrs['err_mean']:>11.3f}{mark}")
        if edge:
            logger.warning("Meilleure valeur au bord de la grille pour %s : à discuter avant d'élargir.",
                           ", ".join(edge))

        report.append({
            "etape": number, "reglages": list(stage), "retenu": best, "au_bord": edge,
            "essais": [{"valeurs": values, "ce": t.value, "err": t.user_attrs["err_mean"],
                        "ce_blocs": t.user_attrs["ce_folds"], "err_blocs": t.user_attrs["err_folds"],
                        "repris_de": t.user_attrs.get("repris_de"),
                        "reseaux": t.user_attrs["reseaux"]} for values, t in done],
        })
        content = {"experience": experiment, "graine": seed, "signature": signature, "repris": inherited,
                   "reglages": dict(retained), "termine": number == len(stages), "etapes": report}
        S.save_choice(path, content)

        figure = save_validation_curves(
            study, stage, Path(paths["figures"]) / "hpo" / f"{name}_courbes_validation.png",
            title=f"{experiment}, étape {number} : validation croisée, courbes moyennes sur les blocs")
        if figure is not None:
            logger.info("Courbes de validation moyennes : %s", figure)

    logger.info("Réglages retenus : %s", describe(retained))
    logger.info("Recherche terminée : %s", path)
    return content


def main():
    """Lit la config et les arguments, puis fait ou reprend la recherche."""
    #  Arguments : la config, et quelques valeurs qu'on peut remplacer ponctuellement.
    parser = argparse.ArgumentParser(description="Recherche des hyperparamètres par étapes (Optuna)")
    parser.add_argument("--config", type=Path, required=True,
                        help="config de l'expérience (configs/vat_mlp.yaml, sup_cnn.yaml, ...)")
    parser.add_argument("--seed", type=int, default=None, help="remplace hpo.seed")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--n-updates", type=int, default=None, help="remplace hpo.n_updates")
    length.add_argument("--essai", type=int, default=None, metavar="PAS",
                        help="essai court de PAS pas, écrit à part dans results/essai_PAS/")
    parser.add_argument("--storage", default=None, help="remplace paths.storage")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"],
                        help="niveau de détail des messages (défaut : INFO)")
    parser.add_argument("--log-file", type=Path, default=None,
                        help="fichier où recopier les messages (par ex. sur Google Drive)")
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)

    cfg = load_config(args.config)
    adjust = None
    if args.essai is not None:
        def adjust(config):
            return trial_settings(config, args.essai)

        cfg = adjust(cfg)
    if args.seed is not None:
        cfg["hpo"]["seed"] = args.seed
    if args.n_updates is not None:
        cfg["hpo"]["n_updates"] = args.n_updates
    if args.storage is not None:
        cfg["paths"]["storage"] = args.storage

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Recherche | %s | config %s | graine %d | %d pas par bloc | %s",
                experiment_name(cfg), args.config, cfg["hpo"]["seed"], cfg["hpo"]["n_updates"], device)
    logger.info("Base Optuna : %s", cfg["paths"]["storage"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        run_search(args.config, cfg, device, adjust)
    except S.SearchError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
