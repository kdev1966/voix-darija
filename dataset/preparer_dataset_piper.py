#!/usr/bin/env python3
"""Prépare le dataset Piper phase A à partir des 4 sessions darija.

Pourquoi pas le simple découpage par silences de verifier_session.py ?
Mesuré le 2026-12-13 sur les sessions réelles : avec un seuil bas
(bruit + 12 dB), des souffles/pauses basses comptent comme parole et
fusionnent des phrases (session 01 : un « segment » de 6,4 s pour une
phrase courte ; sessions 03/04 : 20 et 22 segments au lieu de 25, donc
des étiquettes décalées). Ici :

1. VAD plus haut (bruit + 18 dB, borné [-48, -38] dBFS), rafales de
   parole séparées par >= 0,20 s de silence ;
2. programmation dynamique : partitionner les rafales en exactement
   25 phrases par session, en minimisant l'écart entre durée de parole
   et durée attendue (proportionnelle au nombre de phonèmes du script),
   avec pénalité pour les longs silences internes et récompense pour
   couper sur un long silence ;
3. export WAV mono 22 050 Hz (qualité Piper « medium ») avec 0,25 s de
   marge dans les silences voisins, sans franchir leur milieu.

Sorties dans dataset/piper/ :
- wav/darija_001.wav ... darija_100.wav
- metadata.csv  (format Piper --data.data_type phoneme_ids :
  fichier|texte arabizi|ids de phonèmes séparés par des espaces)
- phoneme_id_map.json  (_=0 PAD, ^=1 BOS, $=2 EOS, puis nos symboles ;
  « | » du TSV devient l'espace, frontière de mot ; les géminées
  type « l: » restent un seul symbole)
- rapport-decoupage.md  (durées, ratios, phrases à écouter en priorité)

Aucune dépendance hors bibliothèque standard + ffmpeg.
"""
import csv
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR_VAD = 24000
SR_SORTIE = 22050
FRAME = int(SR_VAD * 0.02)
SILENCE_MIN = 0.20
RAFALE_MIN = 0.15
MARGE = 0.25


def convertir(source, sr):
    fd, dest = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", source,
         "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", dest],
        check=True,
    )
    return dest


def lire(path):
    with wave.open(path) as w:
        n = w.getnframes()
        return list(struct.unpack(f"<{n}h", w.readframes(n)))


def rafales(ech):
    niveaux = []
    for i in range(0, len(ech), FRAME):
        t = ech[i:i + FRAME]
        rms = math.sqrt(sum(x * x for x in t) / len(t)) if t else 0
        niveaux.append(20 * math.log10(rms / 32768) if rms else -120.0)
    tries = sorted(niveaux)
    bruit = tries[len(tries) // 10]
    seuil = min(max(bruit + 18, -48.0), -38.0)
    segs, debut, silence, fin = [], None, 0.0, 0.0
    for i, niv in enumerate(niveaux):
        t = i * FRAME / SR_VAD
        if niv > seuil:
            if debut is None:
                debut = t
            silence = 0.0
            fin = t + FRAME / SR_VAD
        elif debut is not None:
            silence += FRAME / SR_VAD
            if silence >= SILENCE_MIN:
                if fin - debut >= RAFALE_MIN:
                    segs.append((debut, fin))
                debut = None
    if debut is not None and fin - debut >= RAFALE_MIN:
        segs.append((debut, fin))
    return segs, bruit, seuil


def partitionner(raf, comptes):
    """DP : exactement len(comptes) phrases, rafales contiguës."""
    n, k_max = len(raf), len(comptes)
    parole = sum(f - d for d, f in raf)
    debit = parole / sum(comptes)  # secondes de parole par phonème
    INF = float("inf")
    dp = [[INF] * (n + 1) for _ in range(k_max + 1)]
    retour = [[None] * (n + 1) for _ in range(k_max + 1)]
    dp[0][0] = 0.0
    for k in range(1, k_max + 1):
        attendu = comptes[k - 1] * debit
        for i in range(k, n + 1 - (k_max - k)):
            for j in range(k - 1, i):
                if dp[k - 1][j] == INF:
                    continue
                duree = sum(raf[t][1] - raf[t][0] for t in range(j, i))
                cout = dp[k - 1][j] + 8.0 * math.log(duree / attendu) ** 2
                for t in range(j, i - 1):  # long silence interne = suspect
                    ecart = raf[t + 1][0] - raf[t][1]
                    cout += 20.0 * max(0.0, ecart - 0.35) ** 2
                if i < n:  # couper sur un long silence = bon signe
                    cout -= 1.5 * min(raf[i][0] - raf[i - 1][1], 1.5)
                if cout < dp[k][i]:
                    dp[k][i] = cout
                    retour[k][i] = j
    groupes, i = [], n
    for k in range(k_max, 0, -1):
        j = retour[k][i]
        groupes.append((j, i))
        i = j
    return list(reversed(groupes)), debit


def main():
    with open(os.path.join(RACINE, "dataset", "phonemes-100-phrases.tsv"),
              encoding="utf-8") as f:
        phrases = list(csv.DictReader(f, delimiter="\t"))
    assert len(phrases) == 100

    # Inventaire de phonèmes, ordre stable : PAD/BOS/EOS puis fréquence.
    compte = {}
    for p in phrases:
        for tok in p["phonemes"].split():
            symbole = " " if tok == "|" else tok
            compte[symbole] = compte.get(symbole, 0) + 1
    symboles = sorted(compte, key=lambda s: (-compte[s], s))
    id_map = {"_": 0, "^": 1, "$": 2}
    for s in symboles:
        id_map[s] = len(id_map)

    sortie = os.path.join(RACINE, "dataset", "piper")
    dossier_wav = os.path.join(sortie, "wav")
    os.makedirs(dossier_wav, exist_ok=True)

    lignes_csv, lignes_rapport = [], []
    total_parole = 0.0
    for session in range(1, 5):
        lot = phrases[(session - 1) * 25:session * 25]
        comptes = [len([t for t in p["phonemes"].split()
                        if t not in ("|", "?", "!")]) for p in lot]
        source = os.path.join(RACINE, "enregistrements",
                              f"session-0{session}.m4a")
        wav_vad = convertir(source, SR_VAD)
        wav_sortie = convertir(source, SR_SORTIE)
        try:
            ech_vad, ech_sortie = lire(wav_vad), lire(wav_sortie)
        finally:
            os.unlink(wav_vad)
            os.unlink(wav_sortie)
        raf, bruit, seuil = rafales(ech_vad)
        groupes, debit = partitionner(raf, comptes)
        lignes_rapport.append(
            f"\n## Session 0{session} — {len(raf)} rafales, "
            f"bruit {bruit:.1f} dBFS, seuil {seuil:.1f} dBFS, "
            f"{debit:.3f} s/phonème\n")
        lignes_rapport.append("| Phrase | Début | Fin | Parole | Attendu | Ratio |")
        lignes_rapport.append("|---|---|---|---|---|---|")
        for idx, ((j, i), phrase, n_phon) in enumerate(
                zip(groupes, lot, comptes)):
            debut, fin = raf[j][0], raf[i - 1][1]
            parole = sum(raf[t][1] - raf[t][0] for t in range(j, i))
            total_parole += parole
            # Marges dans les silences voisins, sans franchir leur milieu.
            avant = raf[j - 1][1] if j > 0 else 0.0
            apres = raf[i][0] if i < len(raf) else len(ech_sortie) / SR_SORTIE
            d_exp = max(debut - MARGE, (avant + debut) / 2, 0.0)
            f_exp = min(fin + MARGE, (fin + apres) / 2,
                        len(ech_sortie) / SR_SORTIE)
            a, b = int(d_exp * SR_SORTIE), int(f_exp * SR_SORTIE)
            nom = f"{phrase['id']}.wav"
            with wave.open(os.path.join(dossier_wav, nom), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR_SORTIE)
                w.writeframes(struct.pack(f"<{b - a}h", *ech_sortie[a:b]))
            # Le mode phoneme_ids stocke les ids tels quels (vérifié dans
            # piper_tts/train/vits/dataset.py) : on émet donc nous-mêmes
            # le motif Piper BOS PAD (phonème PAD)* EOS, comme
            # phonemes_to_ids() de piper_tts/phoneme_ids.py.
            ids = [str(id_map["^"]), str(id_map["_"])]
            for t in phrase["phonemes"].split():
                ids.append(str(id_map[" " if t == "|" else t]))
                ids.append(str(id_map["_"]))
            ids.append(str(id_map["$"]))
            lignes_csv.append(f"{nom}|{phrase['arabizi']}|{' '.join(ids)}")
            ratio = parole / (n_phon * debit)
            alerte = " ⚠️ à écouter" if ratio < 0.7 or ratio > 1.35 else ""
            lignes_rapport.append(
                f"| {phrase['id']} | {debut:.2f} s | {fin:.2f} s | "
                f"{parole:.2f} s | {n_phon * debit:.2f} s | "
                f"{ratio:.2f}{alerte} |")

    with open(os.path.join(sortie, "metadata.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lignes_csv) + "\n")
    with open(os.path.join(sortie, "phoneme_id_map.json"), "w",
              encoding="utf-8") as f:
        json.dump(id_map, f, ensure_ascii=False, indent=2)
        f.write("\n")
    rapport = (
        "# Rapport de découpage — dataset Piper phase A\n\n"
        "Généré par `dataset/preparer_dataset_piper.py` le 2026-12-13. "
        "100 phrases, une par fichier, WAV mono 22 050 Hz dans `wav/`, "
        f"{total_parole:.0f} s de parole au total. Le ratio compare la "
        "durée de parole mesurée à celle attendue d'après le nombre de "
        "phonèmes ; hors [0,70 ; 1,35], la phrase est signalée à écouter "
        "en priorité (débit naturel variable, ou découpage à vérifier).\n"
        + "\n".join(lignes_rapport) + "\n")
    with open(os.path.join(sortie, "rapport-decoupage.md"), "w",
              encoding="utf-8") as f:
        f.write(rapport)
    print(f"OK : 100 wav, {total_parole:.1f} s de parole, "
          f"{len(id_map)} symboles (PAD/BOS/EOS inclus) dans {sortie}")


if __name__ == "__main__":
    sys.exit(main())
