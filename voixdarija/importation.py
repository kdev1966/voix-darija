"""Importer un corpus déjà découpé (une phrase par fichier) comme projet de voix.

    voix importer tunartts --format tunartts --source voix/tunartts/source

Crée voix/<nom>/ comme `voix nouveau`, puis écrit directement ce que
`voix decouper` aurait produit : script.tsv, clips/wav/<id>.wav (mono 16 bits
au sample_rate du projet) et clips/decoupage.json. Les commandes suivantes
(ecouter, dataset, entrainer, tester) s'appliquent ensuite sans changement.
La provenance et la licence du corpus sont notées dans voix.json (« source »).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime

from .projet import ErreurProjet, Projet


@dataclass(frozen=True)
class Entree:
    id: str
    texte: str       # texte lu, dans l'écriture du corpus
    audio: str       # chemin du fichier source


@dataclass(frozen=True)
class Corpus:
    locuteur: str
    dialecte: str
    ecriture: str
    source: dict     # nom, url, licence, citation : recopié dans voix.json


TUNARTTS = Corpus(
    locuteur="TunArTTS (locuteur SP1)",
    dialecte="tunisien",
    ecriture="arabe",
    source={
        "nom": "TunArTTS",
        "url": "https://huggingface.co/datasets/Elyadata/TunArTTS",
        "licence": "CC BY-NC 4.0 (usage non commercial, citer les auteurs)",
        "citation": "Elyadata, « TunArTTS: Tunisian Arabic Text-To-Speech Corpus », "
                    "LREC-COLING 2024, https://aclanthology.org/2024.lrec-main.1467/",
    },
)


def lire_tunartts(source: str) -> list[Entree]:
    """dataset/train.tsv (id, audio, tgt_text vocalisé) et dataset/wav/."""
    tsv = os.path.join(source, "dataset", "train.tsv")
    if not os.path.exists(tsv):
        raise ErreurProjet(f"{tsv} introuvable : --source doit être le dossier téléchargé de TunArTTS")
    with open(tsv, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f, delimiter="\t"))
    entrees = [Entree(f"tunartts_{l['id']}", l["tgt_text"].strip(),
                      os.path.join(source, "dataset", "wav", l["audio"])) for l in lignes]
    absents = [e.audio for e in entrees if not os.path.exists(e.audio)]
    if absents:
        raise ErreurProjet(f"{len(absents)} fichiers audio absents, par exemple {absents[0]}")
    return sorted(entrees, key=lambda e: e.id)


FORMATS = {"tunartts": (TUNARTTS, lire_tunartts)}


def convertir_wav(source: str, dest: str, sr: int) -> float:
    """Convertit en WAV mono 16 bits à `sr` Hz ; rend la durée en secondes."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", source,
                    "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", dest], check=True)
    with wave.open(dest) as w:
        return w.getnframes() / w.getframerate()


def importer(nom: str, format_: str, source: str, locuteur: str | None = None,
             travailleurs: int | None = None) -> tuple[Projet, dict]:
    if format_ not in FORMATS:
        raise ErreurProjet(f"format inconnu {format_!r} (connus : {', '.join(FORMATS)})")
    corpus, lire = FORMATS[format_]
    entrees = lire(source)
    projet = Projet.creer(nom, locuteur or corpus.locuteur, corpus.dialecte, "piper")
    try:
        return projet, _remplir(projet, nom, format_, corpus, entrees, travailleurs)
    except BaseException:
        shutil.rmtree(projet.dossier, ignore_errors=True)   # pas de projet à moitié importé
        raise


def _remplir(projet: Projet, nom: str, format_: str, corpus: Corpus, entrees: list[Entree],
             travailleurs: int | None) -> dict:
    projet.config.update({"ecriture": corpus.ecriture,
                          "source": {**corpus.source, "format": format_,
                                     "importe_le": datetime.now().isoformat(timespec="seconds")}})
    projet.enregistrer_config()
    with open(projet.chemin("script.tsv"), "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.writer(f, delimiter="\t", lineterminator="\n")
        ecrivain.writerow(["id", "texte_arabe" if corpus.ecriture == "arabe" else "arabizi"])
        for e in entrees:
            ecrivain.writerow([e.id, e.texte])
    phrases = projet.phrases()          # vérifie que chaque texte se convertit en phonèmes

    dossier_wav = os.path.join(projet.dossier_clips, "wav")
    os.makedirs(dossier_wav)
    with ThreadPoolExecutor(max_workers=travailleurs or os.cpu_count() or 4) as pool:
        durees = list(pool.map(lambda e: convertir_wav(e.audio, os.path.join(dossier_wav, f"{e.id}.wav"),
                                                       projet.sample_rate), entrees))
    contenu = {
        "genere_par": f"voix importer {nom} --format {format_}",
        "date": datetime.now().isoformat(timespec="seconds"),
        "sample_rate": projet.sample_rate,
        "importe": True,
        "sessions": [],
        "phrases": [{"id": p.id, "parole_s": round(d, 3), "ratio": None, "marge_avant_s": None,
                     "marge_apres_s": None, "alertes": []} for p, d in zip(phrases, durees)],
    }
    with open(os.path.join(projet.dossier_clips, "decoupage.json"), "w", encoding="utf-8") as f:
        json.dump(contenu, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return {"phrases": len(phrases), "duree_s": sum(durees)}
