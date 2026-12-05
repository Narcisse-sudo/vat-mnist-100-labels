"""Entraînement final sur les 100 labels, sans test.

Pour chaque graine : ``train_run`` entraîne le modèle ; le dernier point de
reprise contient le modèle final et sa config. Les réseaux finaux sont listés
dans ``<paths.results>/<nom de la config>_modeles.json``. Le test n'est pas fait
ici : il se fait à la toute fin, une seule fois, avec ``scripts/test.py``.

Les hyperparamètres sont ceux retenus par ``scripts/hpo.py`` (recherche terminée
et faite avec les mêmes réglages), complétés par le fichier de config.
``--sans-recherche`` prend les valeurs du fichier de config telles quelles.

Exemples :
    uv run python scripts/train.py --config configs/vat_cnn.yaml
    uv run python scripts/train.py --config configs/vat_cnn.yaml --sans-recherche --eps 2.0 --seeds 0 1 2
    uv run python scripts/train.py --config configs/vat_cnn.yaml --essai 200   # après hpo.py --essai 200
"""

import argparse
import json
import logging
from pathlib import Path

import torch

from vat_mnist import data as D
from vat_mnist import search as S
from vat_mnist.models import flat_input
from vat_mnist.train import train_run
from vat_mnist.utils import (experiment_name, load_config, run_signature, setup_logging,
                             train_settings, trial_settings)

logger = logging.getLogger("train")


def final_config(config_path, cfg, seed, searched=True, adjust=None):
    """Config d'un entraînement final et réglages issus de la recherche.

    Avec ``searched``, les réglages repris et retenus par la recherche de la graine
    ``hpo.seed`` (ou de ``seed`` si ``train.eps_per_seed``) remplacent ceux du
    fichier ; un ε fixé (``train.eps`` ou ``--eps``) reste prioritaire. Renvoie
    ``(config, réglages retenus)``, les réglages valant None sans recherche.
    """
    fixed = cfg["train"]["eps"]
    if not searched:
        if cfg["method"]["name"] != "baseline" and fixed is None:
            raise S.SearchError("sans recherche, fixez ε (train.eps ou --eps)")
        return cfg, None
    search_seed = seed if cfg["train"]["eps_per_seed"] else cfg["hpo"]["seed"]
    run_cfg, retained = S.retained_config(config_path, cfg, search_seed, adjust)
    if fixed is not None:
        if fixed != retained.get("eps"):
            logger.warning("eps = %s imposé, au lieu de %s retenu par la recherche", fixed, retained.get("eps"))
        run_cfg["train"]["eps"] = fixed
    return run_cfg, retained


def main():
    """Lit la config et les arguments, entraîne chaque graine et liste les réseaux finaux."""
    # 1. Arguments.
    parser = argparse.ArgumentParser(description="Entraînement final sur les 100 labels (sans test)")
    parser.add_argument("--config", type=Path, required=True,
                        help="config de l'expérience (configs/vat_mlp.yaml, sup_cnn.yaml, ...)")
    parser.add_argument("--eps", type=float, default=None, help="remplace train.eps")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="remplace train.seeds")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--n-updates", type=int, default=None, help="remplace train.n_updates")
    length.add_argument("--essai", type=int, default=None, metavar="PAS",
                        help="essai court de PAS pas, avec la recherche faite par hpo.py --essai PAS")
    parser.add_argument("--sans-recherche", action="store_true",
                        help="prendre les valeurs de la config, sans les résultats de scripts/hpo.py")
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
    method, train, paths = cfg["method"]["name"], cfg["train"], cfg["paths"]
    if args.eps is not None:
        if method == "baseline":
            raise SystemExit("La baseline n'a pas de ε : --eps ne s'applique pas.")
        train["eps"] = args.eps
    if args.seeds is not None:
        train["seeds"] = args.seeds
    if args.n_updates is not None:
        train["n_updates"] = args.n_updates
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
    # Réglages de chaque graine, tous contrôlés avant le premier entraînement.
    try:
        plan = [(seed, *final_config(args.config, cfg, seed, not args.sans_recherche, adjust))
                for seed in train["seeds"]]
    except S.SearchError as error:
        raise SystemExit(str(error)) from None

    for seed, run_cfg, retained in plan:
        settings = train_settings(run_cfg, stage="train")
        eps = run_cfg["train"]["eps"]
        if retained is not None:
            logger.info("Réglages de la recherche : %s", retained)
        name = f"{experiment}_seed{seed}" if eps is None else f"{experiment}_eps{eps}_seed{seed}"
        checkpoint = ckpt_root / f"{name}.pt"
        if train["eps_per_seed"] and retained is not None:  # réglages propres à chaque graine
            signature = run_signature(method, train_settings(cfg), eps=train["eps"], par_graine=True)
        else:
            signature = run_signature(method, settings, eps=eps)
        for other, entry in manifest.items():
            if entry.get("reglages") != signature:
                raise SystemExit(
                    f"{manifest_path} contient {other}, entraîné avec d'autres réglages : un résumé ne "
                    "mélange pas des campagnes. Utilisez une autre config, ou supprimez ce fichier."
                )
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
            status_dir=Path(paths["results"]) / "statut",
            run_name=name,
            stage="final",
            **settings,
        )

        # 4. Liste des réseaux finaux de cette config, lue par scripts/test.py.
        manifest[name] = {"experience": experiment, "config": str(args.config), "seed": seed, "eps": eps,
                          "n_updates": train["n_updates"], "checkpoint": checkpoint.as_posix(),
                          "log_dir": (log_root / name).as_posix(), "reglages": signature,
                          "recherche": retained}
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Réseaux finaux listés dans %s. Étape suivante, une seule fois, à la toute fin : "
                "scripts/test.py --config %s", manifest_path, args.config)


if __name__ == "__main__":
    main()
