"""Contrôle qualité d'une session enregistrée, avant le découpage."""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field

from .audio.decoupage import ReglagesDecoupage, charger, detecter_rafales

PIC_SATURATION = 32700        # |échantillon| au-delà : saturé
PIC_TROP_FORT_DB = -1.0       # pic au-dessus : risque de saturation
PIC_TROP_FAIBLE_DB = -20.0    # pic en dessous : enregistrement trop faible
BRUIT_TROP_FORT_DB = -50.0    # bruit de fond au-dessus : pièce bruyante


@dataclass
class RapportSession:
    fichier: str
    format: str = ""
    duree_s: float = 0.0
    pic_db: float = -120.0
    satures: int = 0
    bruit_db: float = 0.0
    rafales: int = 0
    phrases: int = 0
    messages: list[tuple[str, str]] = field(default_factory=list)  # (niveau, texte)

    @property
    def bloquant(self) -> bool:
        return any(niveau == "erreur" for niveau, _ in self.messages)


def decrire_format(source: str) -> tuple[str, bool]:
    """Description lisible du format, et True s'il est compressé avec perte."""
    sortie = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,channels,sample_rate", "-of", "json", source],
        capture_output=True, text=True, check=True).stdout
    flux = json.loads(sortie)["streams"][0]
    codec = flux.get("codec_name", "?")
    canaux = {1: "mono", 2: "stéréo"}.get(int(flux.get("channels", 0)), f"{flux.get('channels')} canaux")
    sr = int(flux.get("sample_rate", 0)) / 1000
    avec_perte = codec in ("aac", "mp3", "opus", "vorbis", "wmav2")
    return f"{codec.upper()} {canaux} {sr:g} kHz", avec_perte


def verifier_session(source: str, phrases_attendues: int,
                     reglages: ReglagesDecoupage = ReglagesDecoupage()) -> RapportSession:
    r = RapportSession(fichier=source, phrases=phrases_attendues)
    r.format, avec_perte = decrire_format(source)
    ech = charger(source, reglages.sr_vad)
    r.duree_s = len(ech) / reglages.sr_vad
    pic = max((abs(x) for x in ech), default=0)
    r.pic_db = 20 * math.log10(pic / 32768) if pic else -120.0
    r.satures = sum(1 for x in ech if abs(x) >= PIC_SATURATION)
    raf, r.bruit_db, _ = detecter_rafales(ech, reglages)
    r.rafales = len(raf)

    m = r.messages
    if avec_perte:
        m.append(("info", f"format compressé avec perte ({r.format}) : acceptable pour un "
                          "test, préférer WAV mono pour les enregistrements définitifs"))
    if r.satures:
        m.append(("alerte", f"{r.satures} échantillons saturés : s'éloigner du micro"))
    elif r.pic_db > PIC_TROP_FORT_DB:
        m.append(("alerte", f"pic à {r.pic_db:.1f} dBFS, proche de la saturation"))
    if r.pic_db < PIC_TROP_FAIBLE_DB:
        m.append(("alerte", f"pic à {r.pic_db:.1f} dBFS : enregistrement trop faible"))
    if r.bruit_db > BRUIT_TROP_FORT_DB:
        m.append(("alerte", f"bruit de fond à {r.bruit_db:.1f} dBFS : pièce trop bruyante"))
    if r.rafales < phrases_attendues:
        m.append(("erreur", f"{r.rafales} blocs de parole pour {phrases_attendues} phrases : "
                            "des phrases sont collées (laisser 1 à 2 s de silence entre elles)"))
    elif r.rafales > 1.5 * phrases_attendues:
        m.append(("alerte", f"{r.rafales} blocs de parole pour {phrases_attendues} phrases : "
                            "beaucoup de pauses, bruits ou reprises — écouter le découpage"))
    return r
