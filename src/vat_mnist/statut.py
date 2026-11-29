"""Statut en direct des entraînements, pour la feuille de route.

Chaque entraînement écrit lui-même où il en est (en cours, fini, échec), son pas
et sa dernière mesure de validation. Il n'y a rien à cocher à la main.

- Un fichier par machine : ``<paths.results>/statut/<machine>.json``. Deux
  personnes qui committent leur fichier ne se gênent donc jamais.
- Nom de la machine : la variable d'environnement ``VAT_MACHINE`` si elle existe
  (par ex. ``colab-ousmane`` dans le carnet Colab), sinon le nom de l'ordinateur.
- ``scripts/statut.py`` rassemble tous les fichiers en un tableau, et peut le
  recopier dans ``FEUILLE_DE_ROUTE.md``, entre les deux balises ``statut``.

On n'y écrit jamais rien qui vienne du test : seulement la validation. Le statut
n'est qu'un suivi : une écriture impossible (Drive indisponible, fichier abîmé)
est signalée et n'arrête pas l'entraînement.
"""

import json
import logging
import os
import platform
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

# Un entraînement « en cours » sans nouvelle depuis ce délai a sans doute été coupé.
STALE_AFTER = timedelta(hours=2)

BEGIN, END = "<!-- statut:debut -->", "<!-- statut:fin -->"


def machine_name():
    """Nom de la machine : ``VAT_MACHINE``, sinon le nom de l'ordinateur."""
    return os.environ.get("VAT_MACHINE") or platform.node() or "machine"


def now():
    """Heure locale avec son fuseau, à la seconde (ex. ``2026-11-29T01:05:00+01:00``)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_status(status_dir, run_name, **fields):
    """Met à jour l'entrée ``run_name`` du fichier de cette machine et renvoie son chemin."""
    path = Path(status_dir) / f"{machine_name()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        runs = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        runs = {}
    entry = runs.get(run_name, {})
    entry.update(fields, machine=machine_name(), mise_a_jour=now())
    runs[run_name] = entry
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(runs, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


class RunStatus:
    """Statut d'un entraînement ; ne fait rien si ``status_dir`` ou ``run_name`` manque."""

    def __init__(self, status_dir=None, run_name=None, **info):
        self.status_dir, self.run_name, self.info = status_dir, run_name, info

    @property
    def enabled(self):
        return self.status_dir is not None and self.run_name is not None

    def update(self, **fields):
        if not self.enabled:
            return
        try:
            write_status(self.status_dir, self.run_name, **self.info, **fields)
        except (OSError, ValueError) as error:
            logger.warning("Statut non écrit (%s) : l'entraînement continue", error)


def read_all(status_dir):
    """Toutes les entrées de toutes les machines, avec leur nom sous ``"nom"``."""
    entries = []
    for path in sorted(Path(status_dir).glob("*.json")):
        try:
            runs = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        entries += [{"nom": name, **entry} for name, entry in runs.items()]
    return entries


def state(entry, at=None):
    """État affiché : celui écrit par l'entraînement, ou « interrompu ? » s'il ne donne plus signe de vie."""
    etat = entry.get("etat", "?")
    if etat == "en cours" and "mise_a_jour" in entry:
        at = at or datetime.now().astimezone()
        if at - datetime.fromisoformat(entry["mise_a_jour"]) > STALE_AFTER:
            return "interrompu ?"
    return etat


ORDER = {"en cours": 0, "interrompu ?": 1, "échec": 2, "arrêté": 3, "fini": 4}
ICON = {"en cours": "🟡", "interrompu ?": "🟠", "échec": "🔴", "arrêté": "⚪", "fini": "✅"}


def markdown_table(entries, at=None):
    """Tableau Markdown : en cours d'abord, puis le reste, du plus récent au plus ancien."""
    if not entries:
        return "_Aucun entraînement enregistré pour l'instant._"
    rows = sorted(entries, key=lambda e: e.get("mise_a_jour", ""), reverse=True)
    rows.sort(key=lambda e: ORDER.get(state(e, at), 5))
    lines = ["| État | Entraînement | Étape | Machine | Pas | Val. entropie croisée | Val. erreur | Mis à jour |",
             "|---|---|---|---|---|---|---|---|"]
    for e in rows:
        s = state(e, at)
        ce = f"{e['val_ce']:.4f}" if e.get("val_ce") is not None else "–"
        err = f"{100 * e['val_err']:.1f} %" if e.get("val_err") is not None else "–"
        pas = f"{e.get('pas', 0):,}/{e.get('n_pas', 0):,}".replace(",", " ")
        lines.append(f"| {ICON.get(s, '')} {s} | `{e['nom']}` | {e.get('etape', '–')} | {e.get('machine', '–')} "
                     f"| {pas} | {ce} | {err} | {e.get('mise_a_jour', '–').replace('T', ' ')} |")
    return "\n".join(lines)


def update_roadmap(roadmap_path, table):
    """Remplace le texte entre les balises ``statut`` de la feuille de route par ``table``."""
    path = Path(roadmap_path)
    text = path.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text or text.index(BEGIN) > text.index(END):
        raise ValueError(f"{path} : balises {BEGIN} et {END} introuvables")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{BEGIN}\n{table}\n{END}{tail}", encoding="utf-8")
