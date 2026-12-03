"""Recherche de ε par validation croisée sur les 100 labels, avec Optuna.

Chaque essai (trial) teste une valeur de ε : un entraînement par bloc de
validation croisée, puis la cross-entropy de validation moyenne sur les blocs.
Tous les réglages (grille de ε, nombre de pas, pruner, dossiers...) viennent du
fichier de config ; les options de la ligne de commande en remplacent quelques-uns.

Exemples :
    uv run python scripts/hpo.py --config configs/vat.yaml
    uv run python scripts/hpo.py --config configs/rpt.yaml --n-updates 200 --storage sqlite:///results/essai.db
"""

import argparse
import logging
from pathlib import Path

import optuna
import torch

from vat_mnist import data as D
from vat_mnist import visualize as V
from vat_mnist.models import flat_input
from vat_mnist.train import train_run
from vat_mnist.utils import experiment_name, load_config, setup_logging, train_settings

logger = logging.getLogger("hpo")


class HypOpt:
    """Objectif Optuna : cross-entropy de validation moyenne sur les blocs.

    Parameters
    ----------
    cfg : dict
        Config de l'expérience (``load_config``) : méthode, modèle, réglages
        d'entraînement et section ``hpo`` (grille de ε, graine, nombre de pas).
    device : str
        Machine de calcul : ``"cpu"`` ou ``"cuda"``.
    log_root : pathlib.Path
        Dossier racine des journaux TensorBoard de la recherche.
    """

    def __init__(self, cfg, device, log_root):
        self.method = cfg["method"]["name"]
        self.experiment = experiment_name(cfg)
        self.seed = cfg["hpo"]["seed"]
        self.eps_grid = cfg["hpo"]["eps_grid"]
        self.settings = train_settings(cfg, stage="hpo")
        self.device = device
        self.log_root = Path(log_root)

    def objective(self, trial):
        """Entraîne un modèle par bloc pour la valeur de ε proposée par Optuna.

        Parameters
        ----------
        trial : optuna.Trial
            Essai en cours ; il fournit ε et reçoit les résultats intermédiaires.

        Returns
        -------
        float
            Cross-entropy de validation moyenne sur les blocs.

        Raises
        ------
        optuna.TrialPruned
            Si l'essai est arrêté tôt parce que ε est peu prometteur.
        """

        eps = trial.suggest_categorical("eps", self.eps_grid)
        logger.info("===== Essai %d | %s | eps = %s =====", trial.number, self.method, eps)

        ces, errs, curves = [], [], []
        for k in range(D.N_FOLDS):
            # a. Données du bloc k : 80 labels pour apprendre, 20 pour valider.
            data = D.load_data(seed=self.seed, fold=k, flatten=flat_input(self.settings["model_name"]))

            # b. Entraînement, avec un dossier TensorBoard par (ε, bloc).
            _, history = train_run(
                data,
                self.method,
                seed=self.seed,
                eps=eps,
                log_dir=self.log_root / self.experiment / f"eps{eps}" / f"fold{k}",
                device=self.device,
                **self.settings,  # réglages de la config (section hpo pour les pas)
            )

            last = history[-1]
            ces.append(last["ce"])
            errs.append(last["err"])
            curves.append(history)
            trial.set_user_attr("curves", curves)
            logger.info("Essai %d, bloc %d : val ce = %.4f | val err = %.2f",
                        trial.number, k, last["ce"], last["err"])

            # Moyenne des blocs déjà faits ; arrêt si ε est peu prometteur.
            trial.report(sum(ces) / len(ces), step=k)
            if trial.should_prune():
                logger.info("Essai %d arrêté après le bloc %d (moins bon que la médiane)",
                            trial.number, k)
                raise optuna.TrialPruned()

        # Détail par bloc, conservé dans la base Optuna .
        trial.set_user_attr("ce_folds", ces)
        trial.set_user_attr("err_folds", errs)
        trial.set_user_attr("err_mean", sum(errs) / len(errs))

        # 4. Objectif à minimiser.
        return sum(ces) / len(ces)


FINISHED = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


def save_validation_curves(study, path, title=None):
    """Figure des courbes de validation moyennes sur les blocs, une par ε.

    Parameters
    ----------
    study : optuna.Study
        Étude de la recherche ; seuls les essais terminés ou arrêtés tôt qui ont
        enregistré leurs courbes (``user_attrs["curves"]``) sont tracés.
    path : pathlib.Path
        Fichier PNG à écrire.
    title : str, optional
        Titre de la figure.

    Returns
    -------
    pathlib.Path or None
        Le fichier écrit, ou None si aucun essai n'a de courbes.
    """
    trials = [t for t in study.trials if t.state in FINISHED and t.user_attrs.get("curves")]
    if not trials:
        return None
    curves = {f"ε = {t.params['eps']}": t.user_attrs["curves"]
              for t in sorted(trials, key=lambda t: t.params["eps"])}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    V.cv_curves_figure(curves, title).savefig(path, dpi=130)
    return path


def queue_missing_eps(study, eps_grid):
    """Met en file d'attente les valeurs de ε de la grille qui restent à tester.

    Un ε est considéré comme fait si un essai terminé ou arrêté tôt (pruned)
    l'a testé. Les essais restés « en cours » (session coupée pendant un
    entraînement) sont marqués comme échoués, et leur ε est refait. Les ε déjà
    en file d'attente ne sont pas ajoutés une seconde fois.

    Parameters
    ----------
    study : optuna.Study
        Étude créée ou reprise par ``main``.
    eps_grid : list of float
        Valeurs de ε à tester (``hpo.eps_grid`` de la config).

    Returns
    -------
    int
        Nombre d'essais à lancer (ε en file d'attente) ; 0 si la grille est finie.
    """
    # Essais interrompus 
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
            logger.warning("Essai %d interrompu (eps = %s) : marqué comme échoué, il sera refait",
                           t.number, t.params.get("eps"))

    done = {t.params["eps"] for t in study.trials if t.state in FINISHED}

    queued = {
        t.system_attrs["fixed_params"]["eps"]
        for t in study.trials
        if t.state == optuna.trial.TrialState.WAITING
    }
    for eps in eps_grid:
        if eps not in done and eps not in queued:
            study.enqueue_trial({"eps": eps})
            queued.add(eps)
    return len(queued)


def main():
    """Lit la config et les arguments, crée ou reprend l'étude Optuna et lance la grille de ε."""
    #  Arguments : la config, et quelques valeurs qu'on peut remplacer ponctuellement.
    parser = argparse.ArgumentParser(description="Recherche de ε par validation croisée (Optuna)")
    parser.add_argument("--config", type=Path, required=True,
                        help="config de l'expérience (configs/rpt.yaml, vat.yaml ou vat_entmin.yaml)")
    parser.add_argument("--seed", type=int, default=None, help="remplace hpo.seed")
    parser.add_argument("--n-updates", type=int, default=None, help="remplace hpo.n_updates")
    parser.add_argument("--storage", default=None, help="remplace paths.storage")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"],
                        help="niveau de détail des messages (défaut : INFO)")
    parser.add_argument("--log-file", type=Path, default=None,
                        help="fichier où recopier les messages (par ex. sur Google Drive)")
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)

    cfg = load_config(args.config)
    method = cfg["method"]["name"]
    if method == "baseline":
        raise SystemExit("La baseline n'a pas de ε à chercher : utilisez scripts/train.py.")
    if args.seed is not None:
        cfg["hpo"]["seed"] = args.seed
    if args.n_updates is not None:
        cfg["hpo"]["n_updates"] = args.n_updates
    if args.storage is not None:
        cfg["paths"]["storage"] = args.storage
    hpo, paths = cfg["hpo"], cfg["paths"]
    experiment = experiment_name(cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Recherche de eps | %s | config %s | graine %d | %d pas par bloc | %s",
                experiment, args.config, hpo["seed"], hpo["n_updates"], device)
    logger.info("Grille de eps : %s | base Optuna : %s", hpo["eps_grid"], paths["storage"])

    #  Créer l'étude, ou la reprendre si elle existe déjà dans la base.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=f"{experiment}_seed{hpo['seed']}",
        storage=paths["storage"],
        # Pas d'arrêt anticipé avant quelques ε terminés, ni avant quelques blocs.
        pruner=optuna.pruners.MedianPruner(n_startup_trials=hpo["pruner_startup_trials"],
                                           n_warmup_steps=hpo["pruner_warmup_folds"]),
        direction="minimize",
        load_if_exists=True,
    )
    rampup = cfg["method"]["alpha_rampup"]
    if study.trials and study.user_attrs.get("alpha_rampup", 0) != rampup:
        raise SystemExit(f"L'étude {study.study_name} de {paths['storage']} a été faite avec "
                         f"alpha_rampup = {study.user_attrs.get('alpha_rampup', 0)}, pas {rampup} : "
                         "supprimez-la ou changez paths.storage.")
    study.set_user_attr("alpha_rampup", rampup)

    #  Grille de ε : chaque valeur manquante est mise en file d'attente, puis
    #  testée une seule fois .
    n_todo = queue_missing_eps(study, hpo["eps_grid"])
    logger.info("%d valeurs de eps déjà faites, %d à tester", len(hpo["eps_grid"]) - n_todo, n_todo)
    if n_todo > 0:
        hypopt = HypOpt(cfg, device, Path(paths["logs"]) / "hpo")
        study.optimize(hypopt.objective, n_trials=n_todo)

    # Tableau des essais  et meilleur ε.
    logger.info("Résultats de la recherche :")
    logger.info(f"{'eps':>6} | {'ce moyenne':>10} | {'err moyenne':>11} | état")
    finished = [t for t in study.trials if t.state in FINISHED]
    for t in sorted(finished, key=lambda t: t.params["eps"]):
        ce = f"{t.value:.4f}" if t.value is not None else "-"
        err = t.user_attrs.get("err_mean")
        err = f"{err:.3f}" if err is not None else "-"
        logger.info(f"{t.params['eps']:>6} | {ce:>10} | {err:>11} | {t.state.name}")
    logger.info("Meilleur eps : %s (ce moyenne = %.4f)", study.best_params["eps"], study.best_value)
    fig = save_validation_curves(
        study, Path(paths["figures"]) / "hpo" / f"{experiment}_seed{hpo['seed']}_courbes_validation.png",
        title=f"{experiment} : validation croisée, courbes moyennes sur les blocs")
    if fig is not None:
        logger.info("Courbes de validation moyennes : %s", fig)


if __name__ == "__main__":
    main()
