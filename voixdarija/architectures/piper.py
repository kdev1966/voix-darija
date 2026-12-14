"""Dataset Piper (VITS) au format phoneme_ids, à partir des clips découpés.

Origine : dataset/preparer_dataset_piper.py écrit par Muse le 2026-12-13
(la partie découpage est dans voixdarija/clips.py). Les sorties sont
identiques à celles de la phase A (test de non-régression).

Sorties dans le dossier de destination :
- wav/<id>.wav : copie des clips ;
- metadata.csv : fichier|texte lu|ids de phonèmes séparés par des espaces
  (Piper : --data.dataset_type phoneme_ids ; la doc officielle dit à tort
  data_type) ;
- phoneme_id_map.json : _=0 PAD, ^=1 BOS, $=2 EOS, puis les symboles par
  fréquence décroissante ; « | » (frontière de mot) devient l'espace.
"""
from __future__ import annotations

import json
import os
import shutil

from ..script import PhraseScript

PAD, BOS, EOS = "_", "^", "$"


def symbole(token: str) -> str:
    return " " if token == "|" else token


def construire_id_map(phrases: list[PhraseScript]) -> dict[str, int]:
    """PAD/BOS/EOS puis symboles par fréquence décroissante (ordre stable)."""
    compte: dict[str, int] = {}
    for p in phrases:
        for tok in p.phonemes.split():
            s = symbole(tok)
            compte[s] = compte.get(s, 0) + 1
    id_map = {PAD: 0, BOS: 1, EOS: 2}
    for s in sorted(compte, key=lambda s: (-compte[s], s)):
        id_map[s] = len(id_map)
    return id_map


def ids_phrase(phrase: PhraseScript, id_map: dict[str, int]) -> list[int]:
    """Motif Piper BOS PAD (phonème PAD)* EOS, comme phonemes_to_ids().

    En mode phoneme_ids, Piper stocke les ids tels quels (vérifié dans
    piper_tts/train/vits/dataset.py) : c'est donc à nous d'émettre ce motif.
    """
    ids = [id_map[BOS], id_map[PAD]]
    for tok in phrase.phonemes.split():
        ids += [id_map[symbole(tok)], id_map[PAD]]
    ids.append(id_map[EOS])
    return ids


def ecrire_dataset(phrases: list[PhraseScript], dossier_clips: str, sortie: str) -> dict:
    """Écrit le dataset Piper dans `sortie` à partir des clips de `dossier_clips`."""
    manquants = [p.id for p in phrases
                 if not os.path.exists(os.path.join(dossier_clips, "wav", f"{p.id}.wav"))]
    if manquants:
        raise FileNotFoundError(f"clips manquants ({len(manquants)}) : {', '.join(manquants[:5])}… "
                                "— lancer d'abord le découpage")
    id_map = construire_id_map(phrases)
    dossier_wav = os.path.join(sortie, "wav")
    if os.path.isdir(dossier_wav):
        shutil.rmtree(dossier_wav)
    os.makedirs(dossier_wav)
    lignes = []
    for p in phrases:
        nom = f"{p.id}.wav"
        shutil.copyfile(os.path.join(dossier_clips, "wav", nom), os.path.join(dossier_wav, nom))
        lignes.append(f"{nom}|{p.texte}|{' '.join(str(i) for i in ids_phrase(p, id_map))}")
    with open(os.path.join(sortie, "metadata.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lignes) + "\n")
    with open(os.path.join(sortie, "phoneme_id_map.json"), "w", encoding="utf-8") as f:
        json.dump(id_map, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return {"phrases": len(lignes), "symboles": len(id_map)}


# --- Entraînement sur Kaggle -------------------------------------------------
NOTEBOOK_KAGGLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "piper_kaggle.ipynb")


def notebook_kaggle(nom_voix: str, phrases: int, sample_rate: int, entrainement: dict,
                    reprendre: bool = False) -> dict:
    """Notebook d'entraînement : le modèle piper_kaggle.ipynb, réglages remplis.

    `entrainement` : réglages de voix.json (voir projet.ENTRAINEMENT).
    `reprendre` : repartir du checkpoint du dataset de reprise (--ckpt_path).
    """
    valeurs = {
        "VOICE_NAME": nom_voix,
        "PHRASES": phrases,
        "SAMPLE_RATE": sample_rate,
        "EPOCHS": int(entrainement["epochs"]),
        "BATCH_SIZE": int(entrainement["lot"]),
        "VALIDATION_EVERY": int(entrainement["validation_tous_les"]),
        "VOCODER_WARMSTART_CKPT": str(entrainement["warmstart_vocodeur"]),
        "KEEP_CHECKPOINT": bool(entrainement["garder_checkpoint"]),
        "DUREE_MAX_H": float(entrainement["duree_max_h"]),
        "REPRENDRE": bool(reprendre),
    }
    with open(NOTEBOOK_KAGGLE, encoding="utf-8") as f:
        notebook = json.load(f)
    cellules = [c for c in notebook["cells"] if "parametres" in c["metadata"].get("tags", [])]
    if len(cellules) != 1:
        raise ValueError(f"{NOTEBOOK_KAGGLE} : il faut exactement une cellule « parametres »")
    cellule = cellules[0]
    attendus = [l.split("=")[0].strip() for l in cellule["source"]
                if "=" in l and not l.lstrip().startswith("#")]
    if sorted(attendus) != sorted(valeurs):
        raise ValueError(f"réglages du modèle {attendus} ≠ réglages fournis {sorted(valeurs)}")
    lignes = ["# --- Réglages : écrits par `voix entrainer` ----------------------------------\n"]
    lignes += [f"{nom} = {valeurs[nom]!r}\n" for nom in attendus]
    lignes[-1] = lignes[-1].rstrip("\n")
    cellule["source"] = lignes
    return notebook
