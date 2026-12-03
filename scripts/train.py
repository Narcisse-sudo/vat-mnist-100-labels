"""Entraînement sur les 100 labels, puis évaluation unique sur le test.

Pour chaque graine : ``train_run`` entraîne le modèle (le dernier point de
reprise contient le modèle final), puis ``test_model`` l'évalue une seule fois
sur les 10 000 images du test officiel. Tous les réglages (graines, ε, nombre
de pas, dossiers...) viennent du fichier de config ; les options de la ligne de
commande en remplacent quelques-uns.

Exemples :
    uv run python scripts/train.py --config configs/baseline.yaml
    uv run python scripts/train.py --config configs/vat.yaml            # ε : train.eps, ou la recherche
    uv run python scripts/train.py --config configs/vat.yaml --eps 2.0 --seeds 0 1 2
"""

import argparse
import json
import logging
import statistics
from pathlib import Path

import optuna
import torch

from vat_mnist import data as D
from vat_mnist.evaluate import test_model
from vat_mnist.models import flat_input
from vat_mnist.train import train_run
from vat_mnist.utils import experiment_name, load_config, setup_logging, train_settings

logger = logging.getLogger("train")


def choose_eps(method, eps, storage, hpo_seed, experiment=None, alpha_rampup=0):
    """ε de l'entraînement final : None pour la baseline, sinon ``eps`` s'il est fixé,
    sinon le meilleur ε de l'étude ``<experiment>_seed<hpo_seed>`` (``experiment`` :
    nom de l'expérience, ``method`` par défaut), qui doit avoir été faite avec la
    même montée ``alpha_rampup``."""
    if method == "baseline":
        return None
    if eps is not None:
        logger.info("eps = %s (fixé dans la config ou par --eps)", eps)
        return eps

    study_name = f"{experiment or method}_seed{hpo_seed}"
    try:
        study = optuna.load_study(study_name=study_name, storage=storage)
    except KeyError:
        raise ValueError(
            f"étude {study_name!r} absente de {storage} : lancez d'abord "
            f"scripts/hpo.py --config configs/{method}.yaml --seed {hpo_seed}, "
            f"ou fixez train.eps dans la config (ou --eps)"
        ) from None
    if study.user_attrs.get("alpha_rampup", 0) != alpha_rampup:
        raise ValueError(
            f"étude {study_name!r} faite avec alpha_rampup = {study.user_attrs.get('alpha_rampup', 0)}, "
            f"pas {alpha_rampup} : relancez scripts/hpo.py --config configs/{method}.yaml"
        )
    best = study.best_params["eps"]
    logger.info("eps = %s (meilleur eps de l'étude %s, val ce = %.4f)",
                best, study_name, study.best_value)
    return best


def main():
    """Lit la config et les arguments, entraîne et teste chaque graine, puis résume."""
    # 1. Arguments 
    parser = argparse.ArgumentParser(description="Entraînement sur les 100 labels et test")
    parser.add_argument("--config", type=Path, required=True,
                        help="config de l'expérience (configs/baseline.yaml, rpt.yaml, ...)")
    parser.add_argument("--eps", type=float, default=None, help="remplace train.eps")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="remplace train.seeds")
    parser.add_argument("--n-updates", type=int, default=None, help="remplace train.n_updates")
    parser.add_argument("--storage", default=None, help="remplace paths.storage")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"],
                        help="niveau de détail des messages (défaut : INFO)")
    parser.add_argument("--log-file", type=Path, default=None,
                        help="fichier où recopier les messages (par ex. sur Google Drive)")
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)

    cfg = load_config(args.config)
    method, train, paths = cfg["method"]["name"], cfg["train"], cfg["paths"]
    if args.eps is not None:
        if method == "baseline":
            raise SystemExit("La baseline n'a pas de ε : --eps ne s'applique pas.")
        train["eps"] = args.eps
    if args.seeds is not None:
        train["seeds"] = args.seeds
    if args.n_updates is not None:
        train["n_updates"] = args.n_updates
    if args.storage is not None:
        paths["storage"] = args.storage
    settings = train_settings(cfg, stage="train")
    experiment = experiment_name(cfg)
    ckpt_root, log_root = Path(paths["checkpoints"]), Path(paths["logs"]) / "train"

    # 2. Machine de calcul.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Entraînement | %s | config %s | graines %s | %d pas | %s",
                method, args.config, train["seeds"], train["n_updates"], device)

    # 3. Pour chaque graine : choisir ε, entraîner, puis tester une seule fois.
    results = []
    for seed in train["seeds"]:
      
        hpo_seed = seed if train["eps_per_seed"] else cfg.get("hpo", {}).get("seed", 0)
        eps = choose_eps(method, train["eps"], paths["storage"], hpo_seed, experiment,
                         settings["alpha_rampup"])
        name = f"{experiment}_seed{seed}" if eps is None else f"{experiment}_eps{eps}_seed{seed}"
        checkpoint = ckpt_root / f"{name}.pt"
        logger.info("===== %s =====", name)

        # Entraînement : 100 labels et 40 000 images
        train_run(
            D.load_data(seed=seed, flatten=flat_input(settings["model_name"])),
            method,
            seed=seed,
            eps=eps,
            log_dir=log_root / name,
            checkpoint_path=checkpoint,
            device=device,
            **settings, 
        )

        # Phase de test, après l'entraînement : courbe de test (instantanés),
        # métriques, matrice de confusion, figures (test_model affiche le résultat).
        result = test_model(checkpoint, device=device, log_dir=log_root / name,
                            out_dir=Path(paths["results"]) / "probs",
                            figures_dir=Path(paths["figures"]) / "modeles")
        result["checkpoint"] = str(checkpoint)
        results.append(result)

    # 4. Tableau par graine, puis moyenne ± écart-type sur les graines.
    logger.info("Résultats sur le test :")
    logger.info(f"{'graine':>6} | {'eps':>5} | {'erreur':>8} | {'exactitude':>10} | {'F1 macro':>8}")
    for r in results:
        logger.info(f"{r['seed']:>6} | {str(r['eps']):>5} | {100 * r['test_err']:>6.2f} % | "
                    f"{100 * r['test_acc']:>8.2f} % | {r['test_f1_macro']:>8.4f}")
    summary = {"method": method, "config": str(args.config), "n_updates": train["n_updates"]}
    for key, scale in [("err", 100), ("acc", 100), ("f1_macro", 1)]:
        values = [scale * r[f"test_{key}"] for r in results]
        summary[f"{key}_mean"] = statistics.mean(values)
        summary[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else None
    if summary["err_std"] is None:
        logger.info("Erreur de test : %.2f %% (une seule graine)", summary["err_mean"])
    else:
        logger.info("Erreur de test : %.2f ± %.2f %% | exactitude %.2f ± %.2f %% | F1 macro %.4f ± %.4f "
                    "(%d graines)", summary["err_mean"], summary["err_std"], summary["acc_mean"],
                    summary["acc_std"], summary["f1_macro_mean"], summary["f1_macro_std"], len(results))

    # 5. Résultats enregistrés pour le rapport (un fichier par config : une
    #    seconde config de la même méthode n'écrase pas la première).
    out_dir = Path(paths["results"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.config.stem}.json"
    summary["runs"] = results
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Résultats écrits dans %s", out)


if __name__ == "__main__":
    main()
