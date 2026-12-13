"""Dataset Piper (VITS) au format phoneme_ids.

Origine : dataset/preparer_dataset_piper.py écrit par Muse le 2026-12-13,
réorganisé en fonctions ; les sorties sont identiques (test de non-régression).

Sorties dans le dossier de destination :
- wav/<id>.wav : une phrase par fichier, mono, 16 bits, `sr` Hz ;
- metadata.csv : fichier|texte arabizi|ids de phonèmes séparés par des espaces
  (Piper : --data.dataset_type phoneme_ids ; la doc officielle dit à tort
  data_type) ;
- phoneme_id_map.json : _=0 PAD, ^=1 BOS, $=2 EOS, puis les symboles par
  fréquence décroissante ; « | » (frontière de mot) devient l'espace ;
- rapport-decoupage.md : bornes, durées et phrases à écouter en priorité.
"""
from __future__ import annotations

import datetime
import json
import os

from ..audio.decoupage import ReglagesDecoupage, decouper_session, ecrire_wav
from ..script import PhraseScript

PAD, BOS, EOS = "_", "^", "$"
PROSODIE = ("?", "!")
RATIO_MIN, RATIO_MAX = 0.70, 1.35   # hors de cet intervalle : phrase à écouter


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


def nombre_phonemes(phrase: PhraseScript) -> int:
    return len([t for t in phrase.phonemes.split() if t != "|" and t not in PROSODIE])


def ecrire_dataset(phrases: list[PhraseScript],
                   sessions: list[tuple[str, int, int]],
                   sortie: str,
                   sr: int = 22050,
                   reglages: ReglagesDecoupage = ReglagesDecoupage(),
                   generateur: str = "voixdarija") -> dict:
    """Découpe les sessions et écrit le dataset Piper dans `sortie`.

    `sessions` : (fichier audio, indice de la première phrase, indice de fin
    exclu) dans `phrases`, dans l'ordre de lecture.
    """
    id_map = construire_id_map(phrases)
    dossier_wav = os.path.join(sortie, "wav")
    os.makedirs(dossier_wav, exist_ok=True)

    lignes_csv: list[str] = []
    lignes_rapport: list[str] = []
    total_parole = 0.0
    a_ecouter: list[str] = []
    for numero, (source, debut_lot, fin_lot) in enumerate(sessions, start=1):
        lot = phrases[debut_lot:fin_lot]
        comptes = [nombre_phonemes(p) for p in lot]
        session = decouper_session(source, comptes, sr, reglages)
        lignes_rapport.append(
            f"\n## Session {numero:02d} — {len(session.rafales)} rafales, "
            f"bruit {session.bruit_db:.1f} dBFS, seuil {session.seuil_db:.1f} dBFS, "
            f"{session.debit:.3f} s/phonème\n")
        lignes_rapport.append("| Phrase | Début | Fin | Parole | Attendu | Ratio |")
        lignes_rapport.append("|---|---|---|---|---|---|")
        for phrase, decoupe in zip(lot, session.phrases):
            total_parole += decoupe.parole
            nom = f"{phrase.id}.wav"
            ecrire_wav(os.path.join(dossier_wav, nom),
                       session.echantillons[decoupe.a:decoupe.b], sr)
            ids = " ".join(str(i) for i in ids_phrase(phrase, id_map))
            lignes_csv.append(f"{nom}|{phrase.arabizi}|{ids}")
            alerte = ""
            if decoupe.ratio < RATIO_MIN or decoupe.ratio > RATIO_MAX:
                alerte = " ⚠️ à écouter"
                a_ecouter.append(phrase.id)
            lignes_rapport.append(
                f"| {phrase.id} | {decoupe.debut:.2f} s | {decoupe.fin:.2f} s | "
                f"{decoupe.parole:.2f} s | {decoupe.attendu:.2f} s | "
                f"{decoupe.ratio:.2f}{alerte} |")

    with open(os.path.join(sortie, "metadata.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lignes_csv) + "\n")
    with open(os.path.join(sortie, "phoneme_id_map.json"), "w", encoding="utf-8") as f:
        json.dump(id_map, f, ensure_ascii=False, indent=2)
        f.write("\n")
    aujourd_hui = datetime.date.today().isoformat()
    sr_texte = f"{sr:,}".replace(",", " ")   # 22050 -> « 22 050 »
    rapport = (
        "# Rapport de découpage — dataset Piper phase A\n\n"
        f"Généré par `{generateur}` le {aujourd_hui}. "
        f"{len(phrases)} phrases, une par fichier, WAV mono {sr_texte} Hz dans `wav/`, "
        f"{total_parole:.0f} s de parole au total. Le ratio compare la "
        "durée de parole mesurée à celle attendue d'après le nombre de "
        "phonèmes ; hors [0,70 ; 1,35], la phrase est signalée à écouter "
        "en priorité (débit naturel variable, ou découpage à vérifier).\n"
        + "\n".join(lignes_rapport) + "\n")
    with open(os.path.join(sortie, "rapport-decoupage.md"), "w", encoding="utf-8") as f:
        f.write(rapport)
    return {"phrases": len(lignes_csv), "parole_s": total_parole,
            "symboles": len(id_map), "a_ecouter": a_ecouter}
