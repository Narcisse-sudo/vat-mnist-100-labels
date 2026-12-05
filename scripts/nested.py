"""Validation croisée imbriquée : estimation honnête de l'erreur d'une méthode.

Pour chaque bloc externe k (0 à 4), le bloc k est mis complètement de côté
(ni labels, ni lot non labellisé) :

1. ε est choisi par validation croisée sur les 4 autres blocs : pour chaque ε de
   ``nested.eps_grid`` et chaque bloc interne j, apprentissage sur 60 labels et
   mesure sur les 20 du bloc j ; on garde le ε de plus faible cross-entropy de
   validation moyenne ;
2. apprentissage sur les 80 labels des 4 blocs avec ce ε, pendant tous les pas ;
3. mesure sur les 20 images du bloc k, qui n'ont servi à aucun choix.

Avec 60 labels, le mini-lot labellisé est ramené à 60 s'il est plus grand.

Les apprentissages internes (externe k, interne j) et (externe j, interne k) se font
sur les mêmes 60 labels et le même lot non labellisé : un seul est fait, et son réseau
est mesuré sur les deux blocs j et k. Il y a donc 10 apprentissages internes par ε,
au lieu de 20.

La moyenne sur les 5 blocs externes (100 images) estime l'erreur de la méthode
« choisir ε par validation croisée, puis apprendre ». La baseline n'a pas de ε :
seule l'étape 2 est faite. Les autres réglages sont ceux du fichier de config, pas
ceux retenus par ``scripts/hpo.py``. Le test officiel n'est pas utilisé.

Chaque apprentissage terminé est écrit dans un fichier JSON : relancer la
commande reprend là où elle s'était arrêtée. Son réseau est gardé dans
``<paths.checkpoints>/imbriquee/reseaux/``.

Exemples :
    uv run python scripts/nested.py --config configs/vat_cnn.yaml
    uv run python scripts/nested.py --config configs/sup_cnn.yaml --essai 200   # essai court, écrit à part
"""

import argparse
import json
import logging
import math
import statistics
from pathlib import Path

import torch

from vat_mnist import data as D
from vat_mnist.data import md5_json
from vat_mnist.evaluate import evaluate
from vat_mnist.models import flat_input
from vat_mnist.train import save_network, train_run
from vat_mnist.utils import (experiment_name, load_config, run_signature, setup_logging,
                             train_settings, trial_settings)

logger = logging.getLogger("nested")


def choose_eps(inner_ce):
    """ε de plus faible cross-entropy de validation moyenne sur les blocs internes.

    Parameters
    ----------
    inner_ce : dict
        ``{ε: [cross-entropie de validation de chaque bloc interne]}``, dans
        l'ordre de la grille ; à égalité, le premier ε de la grille est gardé.

    Returns
    -------
    float
    """
    return min(inner_ce, key=lambda eps: statistics.mean(inner_ce[eps]))


class NestedCV:
    """Validation croisée imbriquée d'une expérience.

    Parameters
    ----------
    cfg : dict
        Config de l'expérience (``load_config``), section ``nested`` comprise.
    results_path : pathlib.Path
        Fichier JSON des apprentissages terminés (créé ou repris).
    device : str
        ``"cpu"`` ou ``"cuda"``.
    log_root : pathlib.Path, optional
        Dossier racine des journaux TensorBoard ; rien si None.
    """

    def __init__(self, cfg, results_path, device="cpu", log_root=None):
        self.method = cfg["method"]["name"]
        self.experiment = experiment_name(cfg)
        self.seed = cfg["nested"]["seed"]
        self.eps_grid = cfg["nested"]["eps_grid"]
        self.settings = train_settings(cfg, stage="nested")
        self.device = device
        self.log_root = None if log_root is None else Path(log_root)
        self.path = Path(results_path)
        self.status_dir = Path(cfg["paths"]["results"]) / "statut"  # statut en direct (vat_mnist.statut)
        self.checkpoints = Path(cfg["paths"]["checkpoints"]) / "imbriquee"
        self.signature = {**run_signature(self.method, self.settings, seed=self.seed),
                          "eps_grid": self.eps_grid}
        self.runs = {}
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if saved["signature"] != self.signature:
                raise ValueError(f"{self.path} vient d'une autre recherche ({saved['signature']}) : "
                                 "changez de fichier ou supprimez-le")
            self.runs = saved["runs"]

    def _save(self, summary=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        content = {"signature": self.signature, "runs": self.runs, "summary": summary}
        tmp.write_text(json.dumps(content, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def _run(self, key, eps, fold, exclude, twin=None):
        """Un apprentissage (repris du fichier s'il est déjà fait) : mesures finales sur le bloc ``fold``.

        ``twin`` : ``(clé, bloc)`` d'un apprentissage identique, vu depuis l'autre bloc
        externe (``exclude`` et ``fold`` échangés). Le réseau est aussi mesuré sur ce
        bloc, et le résultat enregistré sous cette clé.
        """
        if key in self.runs:
            logger.info("%s : déjà fait (val err = %.2f), ignoré", key, self.runs[key]["err"])
            return self.runs[key]
        flatten = flat_input(self.settings["model_config"]["name"])
        data = D.load_data(seed=self.seed, fold=fold, exclude=exclude, flatten=flatten)
        logger.info("%s : %d labels appris, %d en validation, %d non labellisées",
                    key, len(data["x_l"]), len(data["x_val"]), len(data["x_ul"]))
        settings = dict(self.settings, batch_size_l=min(self.settings["batch_size_l"], len(data["x_l"])))
        code = md5_json(self.signature)[:10]
        checkpoint = self.checkpoints / f"{self.experiment}_{code}_{key.replace('/', '_')}.pt"
        model, history = train_run(
            data, self.method, seed=self.seed, eps=eps, checkpoint_path=checkpoint,
            log_dir=None if self.log_root is None else self.log_root / self.experiment / key,
            device=self.device, status_dir=self.status_dir, run_name=f"{self.experiment}_imbriquee_{key}",
            stage="imbriquée", **settings,
        )
        network = save_network(checkpoint, self.checkpoints / "reseaux" / checkpoint.name)
        self.runs[key] = {"eps": eps, "ce": history[-1]["ce"], "err": history[-1]["err"],
                          "reseau": network.as_posix()}

        if twin is not None and twin[0] not in self.runs:
            twin_key, twin_fold = twin
            twin_data = D.load_data(seed=self.seed, fold=twin_fold, exclude=[fold], flatten=flatten)
            if not all(torch.equal(twin_data[name], data[name]) for name in ("idx_l", "idx_ul")):
                raise RuntimeError(f"{key} et {twin_key} n'apprennent pas sur les mêmes images")
            metrics = evaluate(model, twin_data["x_val"].to(self.device), twin_data["y_val"].to(self.device))
            self.runs[twin_key] = {"eps": eps, "ce": metrics["ce"], "err": metrics["err"], "reseau_de": key}
            logger.info("%s : même réseau que %s, mesuré sur le bloc %d (val err = %.2f)",
                        twin_key, key, twin_fold, metrics["err"])
        self._save()
        checkpoint.unlink(missing_ok=True)  # résultat et réseau enregistrés : la reprise ne sert plus
        return self.runs[key]

    def run(self):
        """Lance (ou reprend) les 5 blocs externes et renvoie le résumé.

        Returns
        -------
        dict
            ``outer`` : pour chaque bloc externe, ε choisi et mesures sur ce bloc ;
            ``err_mean``, ``err_std`` et ``ce_mean`` sur les blocs externes.
        """
        outer = []
        for k in range(D.N_FOLDS):
            eps = None
            if self.eps_grid:
                inner = [j for j in range(D.N_FOLDS) if j != k]
                inner_ce = {e: [self._run(f"externe{k}/eps{e}/interne{j}", e, j, [k],
                                          twin=(f"externe{j}/eps{e}/interne{k}", k))["ce"] for j in inner]
                            for e in self.eps_grid}
                eps = choose_eps(inner_ce)
                logger.info("Bloc externe %d : ε choisi = %s (ce moyenne interne : %s)", k, eps,
                            ", ".join(f"{e} → {statistics.mean(c):.4f}" for e, c in inner_ce.items()))
            final = self._run(f"externe{k}/final", eps, k, [])
            logger.info("Bloc externe %d : val err = %.2f | val ce = %.4f", k, final["err"], final["ce"])
            outer.append({"fold": k, "eps": eps, "err": final["err"], "ce": final["ce"]})

        errs = [o["err"] for o in outer]
        summary = {"outer": outer, "err_mean": statistics.mean(errs), "err_std": statistics.stdev(errs),
                   "ce_mean": statistics.mean(o["ce"] for o in outer)}
        self._save(summary)
        return summary


def main():
    """Lit la config et les arguments, puis lance ou reprend la validation croisée imbriquée."""
    parser = argparse.ArgumentParser(description="Validation croisée imbriquée")
    parser.add_argument("--config", type=Path, required=True, help="config de l'expérience (configs/*.yaml)")
    parser.add_argument("--seed", type=int, default=None, help="remplace nested.seed")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--n-updates", type=int, default=None, help="remplace nested.n_updates")
    length.add_argument("--essai", type=int, default=None, metavar="PAS",
                        help="essai court de PAS pas, écrit à part dans results/essai_PAS/")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"],
                        help="niveau de détail des messages (défaut : INFO)")
    parser.add_argument("--log-file", type=Path, default=None,
                        help="fichier où recopier les messages (par ex. sur Google Drive)")
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)

    cfg = load_config(args.config)
    if args.essai is not None:
        cfg = trial_settings(cfg, args.essai)
    if args.seed is not None:
        cfg["nested"]["seed"] = args.seed
    if args.n_updates is not None:
        cfg["nested"]["n_updates"] = args.n_updates
    method, nested, paths = cfg["method"]["name"], cfg["nested"], cfg["paths"]
    results_path = Path(paths["results"]) / "imbriquee" / f"{experiment_name(cfg)}_seed{nested['seed']}.json"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_runs = len(nested["eps_grid"] or []) * math.comb(D.N_FOLDS, 2) + D.N_FOLDS
    logger.info("Validation croisée imbriquée | %s | graine %d | grille %s | %d pas | %d apprentissages | %s",
                method, nested["seed"], nested["eps_grid"], nested["n_updates"], n_runs, device)
    logger.info("Résultats : %s", results_path)

    summary = NestedCV(cfg, results_path, device, Path(paths["logs"]) / "imbriquee").run()

    logger.info("Résultats par bloc externe :")
    logger.info(f"{'bloc':>4} | {'eps':>5} | {'val err':>7} | {'val ce':>7}")
    for o in summary["outer"]:
        logger.info(f"{o['fold']:>4} | {str(o['eps']):>5} | {o['err']:>7.2f} | {o['ce']:>7.4f}")
    logger.info("Erreur estimée de %s : %.2f %% ± %.2f (sur %d images des blocs externes)",
                method, 100 * summary["err_mean"], 100 * summary["err_std"], D.N_LABELED)


if __name__ == "__main__":
    main()
