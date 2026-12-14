"""Convertisseurs texte -> phonèmes, par dialecte et par écriture.

Chaque convertisseur expose `phonemize(texte) -> list[str]` : un symbole par
phonème, « | » entre les mots, « ? » ou « ! » final éventuel.

Écritures : « arabizi » (lettres latines et chiffres) ou « arabe » (écriture
arabe vocalisée).
"""
from __future__ import annotations

from typing import Callable

from . import tunisien, tunisien_arabe

ECRITURES = ("arabizi", "arabe")

CONVERTISSEURS: dict[tuple[str, str], Callable[[str], list[str]]] = {
    ("tunisien", "arabizi"): tunisien.phonemize,
    ("tunisien", "arabe"): tunisien_arabe.phonemize,
}


def convertisseur(dialecte: str, ecriture: str = "arabizi") -> Callable[[str], list[str]]:
    try:
        return CONVERTISSEURS[(dialecte, ecriture)]
    except KeyError:
        connus = ", ".join(f"{d} ({e})" for d, e in sorted(CONVERTISSEURS))
        raise ValueError(f"pas de convertisseur pour {dialecte!r} en écriture {ecriture!r} "
                         f"(disponibles : {connus})") from None


def ecriture_du_texte(texte: str) -> str:
    """« arabe » si le texte contient des lettres arabes, sinon « arabizi »."""
    return "arabe" if tunisien_arabe.contient_arabe(texte) else "arabizi"
