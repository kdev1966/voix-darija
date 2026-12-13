"""Convertisseurs texte -> phonèmes, un par dialecte.

Chaque convertisseur expose `phonemize(texte) -> list[str]` : un symbole par
phonème, « | » entre les mots, « ? » ou « ! » final éventuel.
"""
from __future__ import annotations

from typing import Callable

from . import tunisien

CONVERTISSEURS: dict[str, Callable[[str], list[str]]] = {
    "tunisien": tunisien.phonemize,
}


def convertisseur(dialecte: str) -> Callable[[str], list[str]]:
    try:
        return CONVERTISSEURS[dialecte]
    except KeyError:
        connus = ", ".join(sorted(CONVERTISSEURS))
        raise ValueError(f"dialecte inconnu {dialecte!r} (connus : {connus})") from None
