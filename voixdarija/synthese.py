"""Faire parler un modèle Piper exporté en ONNX, en local et hors ligne.

Même chaîne que pour l'entraînement : texte (arabizi ou arabe vocalisé,
détecté d'après les lettres) → phonèmes (convertisseur du dialecte) → ids avec la carte du modèle (son .onnx.json) au motif
BOS PAD (phonème PAD)* EOS → ONNX Runtime → WAV mono 16 bits.

La partie texte → ids n'utilise que la bibliothèque standard. L'inférence
demande numpy et onnxruntime, installés dans .venv (voir le README) ; ils ne
sont importés qu'au moment de synthétiser. C'est aussi ce que fera embedkit :
mêmes entrées (input, input_lengths, scales), même sortie.
"""
from __future__ import annotations

import array
import json
import os
import time
import wave
from dataclasses import dataclass

from .architectures.piper import BOS, EOS, PAD, symbole
from .phonemes import convertisseur, ecriture_du_texte
from .projet import ErreurProjet


@dataclass(frozen=True)
class Modele:
    onnx: str
    config: dict

    @property
    def sample_rate(self) -> int:
        return int(self.config["audio"]["sample_rate"])

    @property
    def id_map(self) -> dict[str, int]:
        """Carte du .onnx.json (valeurs en listes d'un id) → symbole: id."""
        carte = {}
        for s, v in self.config["phoneme_id_map"].items():
            carte[s] = int(v[0] if isinstance(v, list) else v)
        return carte

    @property
    def reglages(self) -> dict[str, float]:
        defaut = {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8}
        return {**defaut, **self.config.get("inference", {})}


def charger_modele(chemin: str) -> Modele:
    """`chemin` : le .onnx ou le dossier qui le contient."""
    if os.path.isdir(chemin):
        onnx = sorted(f for f in os.listdir(chemin) if f.endswith(".onnx"))
        if len(onnx) != 1:
            raise ErreurProjet(f"{chemin} : il faut exactement un .onnx, trouvé {onnx or 'aucun'}")
        chemin = os.path.join(chemin, onnx[0])
    config = chemin + ".json"
    if not os.path.exists(chemin) or not os.path.exists(config):
        raise ErreurProjet(f"modèle incomplet : il faut {chemin} et {config}")
    with open(config, encoding="utf-8") as f:
        return Modele(chemin, json.load(f))


def dernier_modele(dossier_modeles: str) -> str:
    """Dossier le plus récent de modeles/ qui contient un .onnx (échecs exclus)."""
    candidats = []
    if os.path.isdir(dossier_modeles):
        for nom in sorted(os.listdir(dossier_modeles)):
            d = os.path.join(dossier_modeles, nom)
            if os.path.isdir(d) and not nom.endswith("-echec") and \
                    any(f.endswith(".onnx") for f in os.listdir(d)):
                candidats.append(d)
    if not candidats:
        raise ErreurProjet(f"aucun modèle dans {dossier_modeles} : voix recuperer d'abord")
    return candidats[-1]


def ids_texte(arabizi: str, dialecte: str, id_map: dict[str, int]) -> tuple[list[str], list[int]]:
    """(phonèmes, ids). Erreur claire si un son n'a jamais été vu à l'entraînement.

    `arabizi` : le texte, en arabizi ou en arabe vocalisé (détecté).
    """
    try:
        phonemes = convertisseur(dialecte, ecriture_du_texte(arabizi))(arabizi)
    except ValueError as e:
        raise ErreurProjet(f"{arabizi!r} : {e}") from None
    inconnus = sorted({symbole(p) for p in phonemes} - set(id_map))
    if inconnus:
        raise ErreurProjet(f"{arabizi!r} : son(s) {inconnus} absent(s) du modèle "
                           "(jamais entendus à l'entraînement : à ajouter au script)")
    if not phonemes:
        raise ErreurProjet(f"{arabizi!r} : aucun phonème")
    ids = [id_map[BOS], id_map[PAD]]
    for p in phonemes:
        ids += [id_map[symbole(p)], id_map[PAD]]
    ids.append(id_map[EOS])
    return phonemes, ids


class Synthetiseur:
    def __init__(self, modele: Modele):
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError:
            raise ErreurProjet("numpy et onnxruntime sont nécessaires : "
                               ".venv/bin/pip install onnxruntime numpy") from None
        self.np = np
        self.modele = modele
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(modele.onnx, options, providers=["CPUExecutionProvider"])

    def synthetiser(self, ids: list[int], length_scale: float | None = None) -> tuple[array.array, float]:
        """(échantillons int16, secondes de calcul)."""
        np = self.np
        r = self.modele.reglages
        scales = np.array([r["noise_scale"], length_scale or r["length_scale"], r["noise_w"]],
                          dtype=np.float32)
        debut = time.perf_counter()
        audio = self.session.run(None, {
            "input": np.array([ids], dtype=np.int64),
            "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": scales,
        })[0].reshape(-1)
        calcul = time.perf_counter() - debut
        crete = float(np.max(np.abs(audio))) if audio.size else 0.0
        if crete > 1.0:   # ramène sous la pleine échelle plutôt qu'écrêter
            audio = audio / crete
        pcm = np.clip(audio * 32767, -32768, 32767).astype("<i2")
        return array.array("h", pcm.tobytes()), calcul


def ecrire_wav(chemin: str, echantillons: array.array, sr: int) -> None:
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    with wave.open(chemin, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(echantillons.tobytes())
