"""Découpe des sessions d'un projet en clips (une phrase par fichier WAV).

Sorties dans le dossier des clips :
- wav/<id>.wav : mono, 16 bits, à la fréquence du projet ;
- decoupage.json : pour chaque phrase, bornes, durées, ratio et alertes ;
- rapport-decoupage.md : le même contenu, lisible.

Ces clips ne dépendent d'aucune architecture : `voix dataset` les met ensuite
au format voulu (Piper, plus tard tiny-voca).
"""
from __future__ import annotations

import datetime
import json
import os

from .audio.decoupage import ReglagesDecoupage, decouper_session, ecrire_wav
from .script import PhraseScript

PROSODIE = ("?", "!")
RATIO_MIN, RATIO_MAX = 0.70, 1.35   # hors de cet intervalle : débit suspect
MARGE_MIN_S = 0.10                   # moins de silence que ça avant/après : coupe suspecte


def nombre_phonemes(phrase: PhraseScript) -> int:
    return len([t for t in phrase.phonemes.split() if t != "|" and t not in PROSODIE])


def decouper_sessions(phrases: list[PhraseScript],
                      sessions: list[tuple[str, int, int]],
                      dossier: str,
                      sr: int = 22050,
                      reglages: ReglagesDecoupage = ReglagesDecoupage(),
                      generateur: str = "voixdarija") -> dict:
    """Découpe chaque session (fichier, indice de début, indice de fin exclu).

    Retourne le contenu de decoupage.json.
    """
    dossier_wav = os.path.join(dossier, "wav")
    os.makedirs(dossier_wav, exist_ok=True)
    resultats: list[dict] = []
    resumes_sessions: list[dict] = []
    for numero, (source, debut_lot, fin_lot) in enumerate(sessions, start=1):
        lot = phrases[debut_lot:fin_lot]
        session = decouper_session(source, [nombre_phonemes(p) for p in lot], sr, reglages)
        resumes_sessions.append({
            "numero": numero, "fichier": os.path.basename(source),
            "rafales": len(session.rafales), "bruit_db": session.bruit_db,
            "seuil_db": session.seuil_db, "debit_s_par_phoneme": session.debit,
        })
        for phrase, d in zip(lot, session.phrases):
            ecrire_wav(os.path.join(dossier_wav, f"{phrase.id}.wav"),
                       session.echantillons[d.a:d.b], sr)
            marge_avant = d.debut - d.a / sr
            marge_apres = d.b / sr - d.fin
            alertes = []
            if d.ratio < RATIO_MIN or d.ratio > RATIO_MAX:
                alertes.append("débit")
            if marge_avant < MARGE_MIN_S:
                alertes.append("début serré")
            if marge_apres < MARGE_MIN_S:
                alertes.append("fin serrée")
            resultats.append({
                "id": phrase.id, "session": numero,
                "debut_s": d.debut, "fin_s": d.fin, "parole_s": d.parole,
                "attendu_s": d.attendu, "ratio": d.ratio,
                "marge_avant_s": marge_avant, "marge_apres_s": marge_apres,
                "alertes": alertes,
            })
    contenu = {
        "genere_par": generateur, "date": datetime.date.today().isoformat(),
        "sample_rate": sr, "reglages": reglages.__dict__,
        "sessions": resumes_sessions, "phrases": resultats,
    }
    with open(os.path.join(dossier, "decoupage.json"), "w", encoding="utf-8") as f:
        json.dump(contenu, f, ensure_ascii=False, indent=1)
        f.write("\n")
    with open(os.path.join(dossier, "rapport-decoupage.md"), "w", encoding="utf-8") as f:
        f.write(rapport(contenu))
    return contenu


def rapport(contenu: dict) -> str:
    """Rapport lisible. Les tableaux gardent le format de la phase A."""
    sr_texte = f"{contenu['sample_rate']:,}".replace(",", " ")
    total = sum(p["parole_s"] for p in contenu["phrases"])
    lignes = [
        "# Rapport de découpage\n",
        f"Généré par `{contenu['genere_par']}` le {contenu['date']}. "
        f"{len(contenu['phrases'])} phrases, une par fichier, WAV mono {sr_texte} Hz "
        f"dans `wav/`, {total:.0f} s de parole au total. Le ratio compare la "
        "durée de parole mesurée à celle attendue d'après le nombre de "
        "phonèmes ; hors [0,70 ; 1,35], la phrase est signalée à écouter "
        "en priorité (débit naturel variable, ou découpage à vérifier).",
    ]
    for s in contenu["sessions"]:
        lignes.append(
            f"\n## Session {s['numero']:02d} — {s['rafales']} rafales, "
            f"bruit {s['bruit_db']:.1f} dBFS, seuil {s['seuil_db']:.1f} dBFS, "
            f"{s['debit_s_par_phoneme']:.3f} s/phonème\n")
        lignes.append("| Phrase | Début | Fin | Parole | Attendu | Ratio |")
        lignes.append("|---|---|---|---|---|---|")
        for p in contenu["phrases"]:
            if p["session"] != s["numero"]:
                continue
            alerte = " ⚠️ à écouter" if "débit" in p["alertes"] else ""
            lignes.append(
                f"| {p['id']} | {p['debut_s']:.2f} s | {p['fin_s']:.2f} s | "
                f"{p['parole_s']:.2f} s | {p['attendu_s']:.2f} s | {p['ratio']:.2f}{alerte} |")
    serrees = [p["id"] for p in contenu["phrases"]
               if {"début serré", "fin serrée"} & set(p["alertes"])]
    if serrees:
        lignes.append(f"\n## Coupes serrées (moins de {MARGE_MIN_S:.2f} s de silence "
                      "avant ou après la parole)\n")
        lignes.append(", ".join(serrees))
    return "\n".join(lignes) + "\n"


def lire_decoupage(dossier: str) -> dict:
    chemin = os.path.join(dossier, "decoupage.json")
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)
