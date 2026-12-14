"""Script d'enregistrement : les phrases lues, leur arabizi et leurs phonèmes."""
from __future__ import annotations

import csv
from dataclasses import dataclass


@dataclass(frozen=True)
class PhraseScript:
    id: str          # ex. darija_001 (nom du fichier WAV sans extension)
    arabizi: str     # texte lu, en arabizi
    phonemes: str    # phonèmes séparés par des espaces, « | » entre les mots
    texte_arabe: str = ""

    @property
    def texte(self) -> str:
        """Texte lu, dans l'écriture du projet (arabizi s'il existe, sinon arabe)."""
        return self.arabizi or self.texte_arabe


def lire_script(chemin_tsv: str) -> list[PhraseScript]:
    """Lit un TSV avec les colonnes id, texte_arabe, arabizi, phonemes."""
    with open(chemin_tsv, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f, delimiter="\t"))
    manquantes = {"id", "arabizi", "phonemes"} - set(lignes[0] if lignes else {})
    if manquantes:
        raise ValueError(f"{chemin_tsv} : colonnes manquantes {sorted(manquantes)}")
    return [PhraseScript(l["id"], l["arabizi"], l["phonemes"], l.get("texte_arabe", ""))
            for l in lignes]
