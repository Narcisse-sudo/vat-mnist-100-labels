"""Entraînement final sur les 100 labels, sans test.

Pour chaque graine : ``train_run`` entraîne le modèle ; le dernier point de
reprise contient le modèle final et sa config. Les réseaux finaux sont listés
dans ``<paths.results>/<nom de la config>_modeles.json``. Le test n'est pas fait
ici : il se fait à la toute fin, une seule fois, avec ``scripts/test.py``.
Tous les réglages (graines, ε, nombre de pas, dossiers...) viennent du fichier
de config ; les options de la ligne de commande en remplacent quelques-uns.

Exemples :
    uv run python scripts/train.py --config configs/baseline.yaml
    uv run python scripts/train.py --config configs/vat.yaml            # ε : train.eps, ou la recherche
    uv run python scripts/train.py --config configs/vat.yaml --eps 2.0 --seeds 0 1 2
"""

import argparse
import json
import logging
from pathlib import Path

import optuna
import torch

from vat_mnist import data as D
from vat_mnist.models import flat_input
from vat_mnist.train import train_run
from vat_mnist.utils import experiment_name, load_config, setup_logging, train_settings

logger = logging.getLogger("train")


def choose_eps(method, eps, storage, hpo_seed, experiment=None):
    """ε de l'entraînement final : None pour la baseline, sinon ``eps`` s'il est fixé,
    sinon le meilleur ε de l'étude ``<experiment>_seed<hpo_seed>`` (``experiment`` :
    nom de l'expérience, ``method`` par défaut)."""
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
    best = study.best_params["eps"]
    logger.info("eps = %s (meilleur eps de l'étude %s, val ce = %.4f)",
                best, study_name, study.best_value)
    return best


def main():
    """Lit la config et les arguments, entraîne chaque graine et liste les réseaux finaux."""
    # 1. Arguments 
    parser = argparse.ArgumentParser(description="Entraînement final sur les 100 labels (sans test)")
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

    # 3. Pour chaque graine : choisir ε et entraîner. Pas de test ici : il se fait à
    #    la toute fin, une seule fois, avec scripts/test.py.
    manifest_path = Path(paths["results"]) / f"{args.config.stem}_modeles.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for seed in train["seeds"]:
        hpo_seed = seed if train["eps_per_seed"] else cfg.get("hpo", {}).get("seed", 0)
        eps = choose_eps(method, train["eps"], paths["storage"], hpo_seed, experiment)
        name = f"{experiment}_seed{seed}" if eps is None else f"{experiment}_eps{eps}_seed{seed}"
        checkpoint = ckpt_root / f"{name}.pt"
        logger.info("===== %s =====", name)

        # Entraînement : 100 labels et 40 000 images ; le réseau final et sa config
        # sont dans le point de reprise.
        train_run(
            D.load_data(seed=seed, flatten=flat_input(settings["model_config"]["name"])),
            method,
            seed=seed,
            eps=eps,
            log_dir=log_root / name,
            checkpoint_path=checkpoint,
            device=device,
            **settings,
        )

        # 4. Liste des réseaux finaux de cette config, lue par scripts/test.py.
        manifest[name] = {"experience": experiment, "config": str(args.config), "seed": seed, "eps": eps,
                          "n_updates": train["n_updates"], "checkpoint": checkpoint.as_posix(),
                          "log_dir": (log_root / name).as_posix()}
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Réseaux finaux listés dans %s. Étape suivante, une seule fois, à la toute fin : "
                "scripts/test.py --config %s", manifest_path, args.config)


if __name__ == "__main__":
    main()
