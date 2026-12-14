"""Découpage d'une session enregistrée en phrases.

Origine : dataset/preparer_dataset_piper.py écrit par Muse le 2026-12-13.
Les calculs sont repris à l'identique (le test de non-régression vérifie
qu'ils redonnent les mêmes bornes au centième de seconde).

Méthode :
1. détection de parole (VAD) par niveau RMS sur des trames de 20 ms :
   seuil = bruit de fond + 18 dB, borné à [-48, -38] dBFS ; une « rafale »
   de parole se termine après >= 0,20 s de silence ;
2. programmation dynamique : partitionner les rafales en exactement autant
   de phrases que le script en attend, en minimisant l'écart entre durée de
   parole et durée attendue (proportionnelle au nombre de phonèmes), avec
   pénalité pour les longs silences internes et récompense pour couper sur
   un long silence ;
3. marges de 0,25 s dans les silences voisins, sans franchir leur milieu.
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass


@dataclass(frozen=True)
class ReglagesDecoupage:
    sr_vad: int = 24000           # fréquence d'analyse pour la détection
    trame_s: float = 0.02         # durée d'une trame d'analyse
    ecart_bruit_db: float = 18.0  # seuil = bruit de fond + cet écart
    seuil_min_db: float = -48.0
    seuil_max_db: float = -38.0
    silence_min_s: float = 0.20   # silence qui termine une rafale
    rafale_min_s: float = 0.15    # rafale plus courte = ignorée
    marge_s: float = 0.25         # marge autour de chaque phrase exportée

    @property
    def trame(self) -> int:
        return int(self.sr_vad * self.trame_s)


@dataclass(frozen=True)
class Phrase:
    """Une phrase découpée : bornes de parole et extrait exporté."""
    debut: float      # début de la parole (s)
    fin: float        # fin de la parole (s)
    parole: float     # durée de parole hors silences internes (s)
    attendu: float    # durée attendue d'après le nombre de phonèmes (s)
    a: int            # premier échantillon exporté (fréquence de sortie)
    b: int            # échantillon de fin exporté (exclu)

    @property
    def ratio(self) -> float:
        return self.parole / self.attendu


@dataclass(frozen=True)
class Session:
    rafales: list[tuple[float, float]]
    bruit_db: float
    seuil_db: float
    debit: float               # secondes de parole par phonème
    phrases: list[Phrase]
    echantillons: list[int]    # audio à la fréquence de sortie


def convertir(source: str, sr: int) -> str:
    """Décode `source` en WAV mono 16 bits à `sr` Hz (fichier temporaire)."""
    fd, dest = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", source,
         "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", dest],
        check=True,
    )
    return dest


def lire(path: str) -> list[int]:
    with wave.open(path) as w:
        n = w.getnframes()
        return list(struct.unpack(f"<{n}h", w.readframes(n)))


def charger(source: str, sr: int) -> list[int]:
    chemin = convertir(source, sr)
    try:
        return lire(chemin)
    finally:
        os.unlink(chemin)


def detecter_rafales(ech: list[int], r: ReglagesDecoupage = ReglagesDecoupage()
                     ) -> tuple[list[tuple[float, float]], float, float]:
    """Rafales de parole (début, fin) en secondes, bruit et seuil en dBFS."""
    frame = r.trame
    niveaux = []
    for i in range(0, len(ech), frame):
        t = ech[i:i + frame]
        rms = math.sqrt(sum(x * x for x in t) / len(t)) if t else 0
        niveaux.append(20 * math.log10(rms / 32768) if rms else -120.0)
    tries = sorted(niveaux)
    bruit = tries[len(tries) // 10]
    seuil = min(max(bruit + r.ecart_bruit_db, r.seuil_min_db), r.seuil_max_db)
    segs, debut, silence, fin = [], None, 0.0, 0.0
    for i, niv in enumerate(niveaux):
        t = i * frame / r.sr_vad
        if niv > seuil:
            if debut is None:
                debut = t
            silence = 0.0
            fin = t + frame / r.sr_vad
        elif debut is not None:
            silence += frame / r.sr_vad
            if silence >= r.silence_min_s:
                if fin - debut >= r.rafale_min_s:
                    segs.append((debut, fin))
                debut = None
    if debut is not None and fin - debut >= r.rafale_min_s:
        segs.append((debut, fin))
    return segs, bruit, seuil


def partitionner(raf: list[tuple[float, float]], comptes: list[int]
                 ) -> tuple[list[tuple[int, int]], float]:
    """Regroupe les rafales en exactement len(comptes) phrases contiguës.

    Retourne les groupes (j, i) — rafales raf[j:i] — et le débit mesuré
    (secondes de parole par phonème).
    """
    n, k_max = len(raf), len(comptes)
    if n < k_max:
        raise ValueError(f"{n} rafales de parole détectées pour {k_max} phrases attendues")
    parole = sum(f - d for d, f in raf)
    debit = parole / sum(comptes)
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


def decouper_session(source: str, comptes: list[int], sr_sortie: int,
                     r: ReglagesDecoupage = ReglagesDecoupage()) -> Session:
    """Découpe l'enregistrement `source` en len(comptes) phrases.

    `comptes` : nombre de phonèmes de chaque phrase du script, dans l'ordre
    de lecture.
    """
    ech_vad = charger(source, r.sr_vad)
    ech_sortie = charger(source, sr_sortie)
    raf, bruit, seuil = detecter_rafales(ech_vad, r)
    groupes, debit = partitionner(raf, comptes)
    total = len(ech_sortie) / sr_sortie
    phrases = []
    for (j, i), n_phon in zip(groupes, comptes):
        debut, fin = raf[j][0], raf[i - 1][1]
        parole = sum(raf[t][1] - raf[t][0] for t in range(j, i))
        avant = raf[j - 1][1] if j > 0 else 0.0
        apres = raf[i][0] if i < len(raf) else total
        d_exp = max(debut - r.marge_s, (avant + debut) / 2, 0.0)
        f_exp = min(fin + r.marge_s, (fin + apres) / 2, total)
        phrases.append(Phrase(debut, fin, parole, n_phon * debit,
                              int(d_exp * sr_sortie), int(f_exp * sr_sortie)))
    return Session(raf, bruit, seuil, debit, phrases, ech_sortie)


def ecrire_wav(chemin: str, echantillons: list[int], sr: int) -> None:
    with wave.open(chemin, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack(f"<{len(echantillons)}h", *echantillons))
