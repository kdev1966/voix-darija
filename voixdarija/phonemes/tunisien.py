"""Front-end phonétique darija tunisienne v0 — arabizi canonique -> phonèmes (IPA simplifié).

Origine : dataset/phonemes_darija.py écrit par Muse le 2026-12-13, repris tel
quel (le test de non-régression vérifie qu'il redonne le TSV de référence).

Entrée : transcription arabizi du script d'enregistrement.
Sortie : liste de phonèmes, un symbole par phonème, `:` = consonne géminée
(shadda) ou voyelle longue quand elle est notée doublée, `|` = frontière de mot.

Limites v0 (à corriger dans la transcription, pas dans l'audio) :
- les emphatiques (ṭ ḍ ṣ ẓ) ne sont pas distinguées dans l'arabizi actuel ;
- la longueur des voyelles et l'accent ne sont notés que partiellement ;
- `kh` et `5` coexistent pour /x/ : les deux sont acceptés ici, à uniformiser.
"""
from __future__ import annotations

import re
import sys

# Digraphes d'abord (plus long match), puis symboles simples.
DIGRAPHS = {
    "ch": "ʃ",   # ش
    "kh": "x",   # خ  (aussi noté 5)
    "gh": "ɣ",   # غ
    "dh": "ð",   # ذ  (ظ emphatique non distingué pour l'instant)
    "th": "θ",   # ث
    "ou": "u",   # graphie française de /u/ : youm, khoudh, ghodwa...
}
SIMPLE = {
    "b": "b", "t": "t", "d": "d", "k": "k", "g": "g",      # g = ڨ
    "f": "f", "s": "s", "z": "z", "j": "ʒ", "h": "h",
    "m": "m", "n": "n", "l": "l", "r": "r", "w": "w", "y": "j",
    "p": "p", "v": "v",                                      # emprunts (français)
    "2": "ʔ",   # ء
    "3": "ʕ",   # ع
    "5": "x",   # خ
    "7": "ħ",   # ح
    "9": "q",   # ق
    "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
}
VOWELS = set("aeiou")


EXCEPTIONS = {  # emprunts français lus à la tunisienne, à valider par Othman
    "code": ["k", "o", "d"],
    "internet": ["i", "n", "t", "e", "r", "n", "e", "t"],
}


def phonemize_word(word: str) -> list[str]:
    word = word.lower().replace("'", "").replace("-", "")
    if word in EXCEPTIONS:
        return list(EXCEPTIONS[word])
    out: list[str] = []
    i = 0
    while i < len(word):
        two = word[i:i + 2]
        if two in DIGRAPHS:
            ph, i = DIGRAPHS[two], i + 2
        elif word[i] in SIMPLE:
            ph, i = SIMPLE[word[i]], i + 1
        else:
            raise ValueError(f"symbole inconnu {word[i]!r} dans {word!r}")
        # Gémination / longueur : même phonème répété -> un seul + ':'
        if out and out[-1] == ph:
            out[-1] = ph + ":"
        elif out and out[-1] == ph + ":":
            pass  # triple notation, ignorée
        else:
            out.append(ph)
    return out


def phonemize(text: str) -> list[str]:
    """Phrase arabizi -> phonèmes, '|' entre les mots, ponctuation ignorée
    sauf ? ! . qui deviennent des marqueurs de prosodie finaux."""
    prosody = ""
    if text.rstrip().endswith("?"):
        prosody = "?"
    elif text.rstrip().endswith("!"):
        prosody = "!"
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    out: list[str] = []
    for w in words:
        if out:
            out.append("|")
        out.extend(phonemize_word(w))
    if prosody:
        out.append(prosody)
    return out


if __name__ == "__main__":
    for line in sys.stdin:
        line = line.strip()
        if line:
            print(" ".join(phonemize(line)))
