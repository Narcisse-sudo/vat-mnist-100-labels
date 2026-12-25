"""Règle de lecture des régularisations de la baseline, sur la validation seulement.

Chaque variante est comparée à la baseline sup sur les mêmes 5 blocs de validation :

- phase 1 : la variante passe si sa CE est plus basse que celle de la baseline sur au
  moins 4 blocs sur 5 et si sa CE moyenne est plus basse ;
- phase 2 : trois forces de la variante ; confirmée si la CE moyenne de chacune ne
  dépasse pas celle de la baseline, « gain fragile » si c'est vrai de deux forces
  seulement, rejetée sinon.

Ce module ne lit que les fichiers de la recherche (CE de validation par bloc). Il n'ouvre
jamais les résultats du test.
"""

import json
from pathlib import Path

MIN_BLOCS_GAGNES = 4
N_FORCES = 3


def blocs_gagnes(variante, baseline):
    """Nombre de blocs où la CE de la variante est strictement plus basse."""
    if len(variante) != len(baseline):
        raise ValueError(f"{len(variante)} blocs contre {len(baseline)} pour la baseline")
    return sum(v < b for v, b in zip(variante, baseline))


def moyenne(valeurs):
    return sum(valeurs) / len(valeurs)


def phase1(variante, baseline):
    """Verdict de la phase 1 : dictionnaire (gagnes, ce_variante, ce_baseline, passe)."""
    gagnes = blocs_gagnes(variante, baseline)
    ce_v, ce_b = moyenne(variante), moyenne(baseline)
    return {"gagnes": gagnes, "ce_variante": ce_v, "ce_baseline": ce_b,
            "passe": gagnes >= MIN_BLOCS_GAGNES and ce_v < ce_b}


def phase2(forces, baseline):
    """Verdict de la phase 2 pour les CE par bloc de chaque force (dictionnaire force -> blocs).

    Il faut exactement trois forces : avec une force manquante (session coupée), la règle
    ne peut pas conclure, donc on s'arrête au lieu de rendre un verdict faux.
    """
    if len(forces) != N_FORCES:
        raise ValueError(f"phase 2 : {N_FORCES} forces attendues, {len(forces)} reçues "
                         f"({sorted(forces)}) ; une recherche est peut-être inachevée")
    ce_b = moyenne(baseline)
    meilleures = {force: moyenne(blocs) <= ce_b for force, blocs in forces.items()}
    n = sum(meilleures.values())
    if n == N_FORCES:
        verdict = "confirmée"
    elif n == N_FORCES - 1:
        verdict = "gain fragile"
    else:
        verdict = "rejetée"
    return {"ce_baseline": ce_b, "ce_forces": {f: moyenne(b) for f, b in forces.items()},
            "au_plus_baseline": meilleures, "verdict": verdict}


def essais_derniere_etape(fichier):
    """Essais (valeurs, CE par bloc) de la dernière étape d'un fichier de recherche, inachevée refusée."""
    data = json.loads(Path(fichier).read_text(encoding="utf-8"))
    if not data.get("termine"):
        raise ValueError(f"{fichier} : recherche inachevée")
    return data["etapes"][-1]["essais"], data


def blocs_retenus(fichier):
    """CE par bloc de l'essai retenu d'une recherche terminée (la baseline : sup_cnn)."""
    essais, data = essais_derniere_etape(fichier)
    retenu = data["etapes"][-1]["retenu"]
    for essai in essais:
        if essai["valeurs"] == retenu:
            return essai["ce_blocs"]
    raise ValueError(f"{fichier} : essai retenu {retenu} introuvable")


def blocs_par_valeur(fichier, cle):
    """CE par bloc de chaque valeur essayée du réglage ``cle`` (dernière étape)."""
    essais, _ = essais_derniere_etape(fichier)
    return {essai["valeurs"][cle]: essai["ce_blocs"] for essai in essais}
