"""Darija tunisienne en écriture arabe vocalisée -> phonèmes (IPA simplifié).

Écrit pour TunArTTS (textes vocalisés à la main), utilisable pour tout texte
vocalisé de la même façon. Même convention que le convertisseur arabizi
(tunisien.py) : un symbole par phonème, `:` = consonne géminée (chadda) ou
voyelle longue, `|` entre les mots, `?`/`!` final comme marqueur de prosodie.
Les emphatiques, que l'arabizi ne note pas, sont distinguées ici (sˤ dˤ tˤ ðˤ).

Règles (vérifiées sur les 1 493 phrases de TunArTTS) :
- fatha a, kasra i, damma u ; soukoun : pas de voyelle ; chadda : C: ;
- ا après fatha = a: ; ى final = a: ; آ = ʔa: ;
- ا initial : article (ال) ou voyelle d'appui « e » ; ا nu après une lettre
  sans fatha (بِالـ) et اْ (avec soukoun) : muet ;
- article : الْ + lettre lunaire = « e l » ; ال + lettre solaire (chadda) =
  « e » + consonne géminée, le l est muet ; un ل nu devant une chadda est muet ;
- و / ي : consonnes w / j quand ils portent un signe ; nus, ils allongent la
  voyelle précédente de même timbre (u: / i:), sinon w / j après fatha,
  u / i après une consonne sans voyelle ;
- ة nue en fin de mot : « a » (sauf si la fatha précède déjà) ; ة avec
  soukoun ou voyelle : « t » (état construit : نَبْرِةْ الصُّوتْ) ;
- en fin de mot, la voyelle longue est notée brève (fi, mta:ʕu) ;
- ق reste q : TunArTTS n'écrit pas ڨ ; ڨ s'il apparaît = g.
"""
from __future__ import annotations

import re

FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
SUKUN, SHADDA, FATHATAN, DAMMATAN, KASRATAN = "ْ", "ّ", "ً", "ٌ", "ٍ"
SUPERSCRIPT_ALEF = "ٰ"
TATWEEL = "ـ"
VOYELLES = {FATHA: "a", DAMMA: "u", KASRA: "i"}
TANWIN = {FATHATAN: ["a", "n"], DAMMATAN: ["u", "n"], KASRATAN: ["i", "n"]}
DIACRITIQUES = set(VOYELLES) | set(TANWIN) | {SUKUN, SHADDA, SUPERSCRIPT_ALEF}

CONSONNES = {
    "ب": "b", "ت": "t", "ث": "θ", "ج": "ʒ", "ح": "ħ", "خ": "x", "د": "d", "ذ": "ð",
    "ر": "r", "ز": "z", "س": "s", "ش": "ʃ", "ص": "sˤ", "ض": "dˤ", "ط": "tˤ", "ظ": "ðˤ",
    "ع": "ʕ", "غ": "ɣ", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "ء": "ʔ", "أ": "ʔ", "إ": "ʔ", "ؤ": "ʔ", "ئ": "ʔ",
    "ڨ": "g", "گ": "g", "ڤ": "v", "ڥ": "v", "پ": "p", "چ": "ʃ",
}
LETTRES = set(CONSONNES) | set("اويةىآ")
SOLAIRES = set("تثدذرزسشصضطظلن")


def segmenter(mot: str) -> list[tuple[str, set[str]]]:
    """Mot -> [(lettre, signes diacritiques qui la suivent)]."""
    unites: list[tuple[str, set[str]]] = []
    for ch in mot:
        if ch == TATWEEL:
            continue
        if ch in DIACRITIQUES:
            if unites:
                unites[-1][1].add(ch)
            # sinon : signe orphelin en début de mot (faute de saisie, 2 cas
            # dans TunArTTS : « ِلكْتِيبَة ») : ignoré
        elif ch in LETTRES:
            unites.append((ch, set()))
        else:
            raise ValueError(f"caractère inconnu {ch!r} dans {mot!r}")
    return unites


def voyelle(signes: set[str]) -> list[str]:
    for s, v in VOYELLES.items():
        if s in signes:
            return [v]
    for s, v in TANWIN.items():
        if s in signes:
            return list(v)
    if SUPERSCRIPT_ALEF in signes:
        return ["a:"]
    return []


def allonger(sortie: list[str], timbre: str) -> bool:
    """Allonge la dernière voyelle si elle est de ce timbre (ex. u → u:)."""
    if sortie and sortie[-1] == timbre:
        sortie[-1] = timbre + ":"
        return True
    return False


def derniere_est_consonne(sortie: list[str]) -> bool:
    return bool(sortie) and sortie[-1].rstrip(":") not in ("a", "i", "u", "e")


def phonemize_word(mot: str) -> list[str]:
    unites = segmenter(mot)
    out: list[str] = []
    i = 0
    # Article et ا initial.
    if unites and unites[0][0] == "ا":
        signes0 = unites[0][1]
        if len(unites) > 1 and unites[1][0] == "ل" and not (unites[1][1] & set(VOYELLES)):
            suivante = unites[2] if len(unites) > 2 else None
            out.append("e")
            if suivante and SHADDA in suivante[1] and suivante[0] in SOLAIRES | {"ج"}:
                i = 2                       # ال + solaire : l muet, la chadda gémine
            else:
                out.append("l")             # الْ + lunaire
                i = 2
        elif SUKUN in signes0:
            i = 1                           # اْ : muet
        else:
            out += voyelle(signes0) or ["e"]
            i = 1
    while i < len(unites):
        lettre, signes = unites[i]
        suivante = unites[i + 1] if i + 1 < len(unites) else None
        nu = not (signes & (set(VOYELLES) | set(TANWIN) | {SUKUN, SHADDA}))
        if lettre == "ا":
            if signes & set(VOYELLES):
                out += ["ʔ"] + voyelle(signes)      # ا vocalisé en milieu de mot
            elif SUKUN in signes or not out:
                pass                                # اْ : muet
            elif out[-1] == "a":
                out[-1] = "a:"                      # fatha + ا : a long
            elif derniere_est_consonne(out):
                out.append("a:")
            # sinon (après i, u ou a:) : ا de liaison muet, comme dans بِالـ
        elif lettre == "ى":
            if not allonger(out, "a"):
                out.append("a:")
        elif lettre == "آ":
            out += ["ʔ", "a:"]
        elif lettre == "ة":
            if signes & (set(VOYELLES) | {SUKUN}):
                out += ["t"] + voyelle(signes)
            elif not (out and out[-1] == "a"):
                out.append("a")
        elif lettre in ("و", "ي") and (nu or signes == {SUKUN}):
            timbre, consonne = ("u", "w") if lettre == "و" else ("i", "j")
            if allonger(out, timbre):
                pass
            elif not nu:
                out.append(consonne)                # soukoun : diphtongue (مَوْضُوعْ)
            elif not out:
                out.append(consonne)                # و initial : conjonction w
            elif derniere_est_consonne(out):
                out.append(timbre)
            else:
                out.append(consonne)                # diphtongue : aw, aj
        else:
            if lettre == "ل" and nu and suivante and SHADDA in suivante[1]:
                i += 1                              # ل muet devant une solaire géminée
                continue
            son = {"و": "w", "ي": "j"}.get(lettre) or CONSONNES[lettre]
            out.append(son + (":" if SHADDA in signes else ""))
            out += voyelle(signes)
        i += 1
    if out and out[-1].endswith(":") and out[-1][:-1] in ("a", "i", "u"):
        out[-1] = out[-1][:-1]                      # voyelle finale brève
    return out


def phonemize(text: str) -> list[str]:
    """Phrase en arabe vocalisé -> phonèmes, '|' entre les mots."""
    prosodie = ""
    fin = text.rstrip()
    if fin.endswith(("?", "؟")):
        prosodie = "?"
    elif fin.endswith("!"):
        prosodie = "!"
    mots = re.findall(r"[^\s.,،؛;:!?؟«»\"()\-]+", text)
    out: list[str] = []
    for mot in mots:
        phonemes = phonemize_word(mot)
        if not phonemes:
            continue
        if out:
            out.append("|")
        out += phonemes
    if prosodie and out:
        out.append(prosodie)
    return out


def contient_arabe(texte: str) -> bool:
    return any("؀" <= ch <= "ۿ" for ch in texte)
