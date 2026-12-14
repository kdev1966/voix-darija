"""Projet de voix : un dossier voix/<nom>/ décrit par voix.json.

    voix/<nom>/
      voix.json          réglages (voir MODELE ci-dessous)
      script.tsv         phrases : id, texte_arabe, arabizi [, phonemes]
      enregistrements/   sessions enregistrées (hors git)
      clips/             phrases découpées, produit par `voix decouper` (hors git)
      dataset/<arch>/    dataset d'entraînement, produit par `voix dataset` (hors git)
      ecoute.html        page d'écoute, produite par `voix ecouter` (hors git)
      kaggle/            envoi préparé par `voix entrainer` (hors git)
      modeles/<date>/    modèles rapatriés par `voix recuperer` (hors git)

Les phonèmes sont calculés avec le convertisseur du dialecte, depuis la
colonne arabizi (écriture « arabizi ») ou texte_arabe (écriture « arabe »,
texte vocalisé).
Si script.tsv contient une colonne phonemes, elle doit être identique au
calcul : sinon c'est qu'elle est périmée, et on s'arrête.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, fields

from .audio.decoupage import ReglagesDecoupage
from .phonemes import ECRITURES, convertisseur
from .script import PhraseScript

RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHITECTURES = ("piper",)

MODELE = {
    "locuteur": "",
    "dialecte": "tunisien",
    "ecriture": "arabizi",
    "architecture": "piper",
    "sample_rate": 22050,
    "script": "script.tsv",
    "sessions": [],
    "decoupage": {},
    "entrainement": {},
    "kaggle": {"compte": ""},
}

# Valeurs par défaut de "entrainement" dans voix.json.
ENTRAINEMENT = {
    "epochs": 1000,
    "lot": 16,
    "validation_tous_les": 10,     # epochs entre deux validations (et checkpoints)
    "warmstart_vocodeur": "",      # checkpoint Piper pour démarrer le vocodeur
    "garder_checkpoint": True,     # garder last.ckpt dans la sortie Kaggle
    "duree_max_h": 11.0,           # arrêt propre avant la limite de 12 h d'une session
    # Enchaînement des sessions (voix enchainer) : arrêt quand le meilleur
    # val_mel a gagné moins de progres_min_val_mel (relatif, 0.01 = 1 %)
    # pendant patience_sessions sessions de suite.
    "progres_min_val_mel": 0.01,
    "patience_sessions": 2,
    # Quota GPU hebdomadaire de Kaggle (30 h) : une session coupée par le quota
    # ne rend rien (ni modèle ni checkpoint). La durée de chaque session est
    # donc ramenée à « quota restant - marge_quota_h », et rien n'est lancé
    # s'il reste moins de session_min_h : on attend le renouvellement.
    "marge_quota_h": 0.5,
    "session_min_h": 2.0,
}


class ErreurProjet(Exception):
    """Projet de voix incomplet ou incohérent (message destiné à l'utilisateur)."""


def racine_voix() -> str:
    """Dossier qui contient les projets de voix (VOIX_RACINE ou voix/ du dépôt)."""
    return os.environ.get("VOIX_RACINE", os.path.join(RACINE_DEPOT, "voix"))


@dataclass(frozen=True)
class SessionProjet:
    fichier: str       # chemin absolu de l'enregistrement
    debut: int         # indice de la première phrase dans le script
    fin: int           # indice de fin (exclu)


@dataclass
class Projet:
    nom: str
    dossier: str
    config: dict

    # --- chargement ---------------------------------------------------------
    @classmethod
    def charger(cls, nom: str) -> "Projet":
        dossier = os.path.join(racine_voix(), nom)
        chemin = os.path.join(dossier, "voix.json")
        if not os.path.exists(chemin):
            raise ErreurProjet(f"projet de voix introuvable : {chemin}")
        with open(chemin, encoding="utf-8") as f:
            config = {**MODELE, **json.load(f)}
        projet = cls(nom, dossier, config)
        projet._verifier_config()
        return projet

    @classmethod
    def creer(cls, nom: str, locuteur: str, dialecte: str = "tunisien",
              architecture: str = "piper") -> "Projet":
        if not nom or not all(c.isalnum() or c in "-_" for c in nom):
            raise ErreurProjet(f"nom de projet invalide : {nom!r} (lettres, chiffres, - et _)")
        dossier = os.path.join(racine_voix(), nom)
        if os.path.exists(dossier):
            raise ErreurProjet(f"le projet existe déjà : {dossier}")
        config = {**MODELE, "locuteur": locuteur, "dialecte": dialecte,
                  "architecture": architecture}
        projet = cls(nom, dossier, config)
        projet._verifier_config()
        os.makedirs(os.path.join(dossier, "enregistrements"))
        projet.enregistrer_config()
        with open(projet.chemin("script.tsv"), "w", encoding="utf-8") as f:
            f.write("id\ttexte_arabe\tarabizi\n")
        return projet

    def enregistrer_config(self) -> None:
        with open(self.chemin("voix.json"), "w", encoding="utf-8") as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)
            f.write("\n")

    def _verifier_config(self) -> None:
        c = self.config
        if c["architecture"] not in ARCHITECTURES:
            raise ErreurProjet(f"architecture inconnue {c['architecture']!r} "
                               f"(disponibles : {', '.join(ARCHITECTURES)})")
        if c["ecriture"] not in ECRITURES:
            raise ErreurProjet(f"écriture inconnue {c['ecriture']!r} (connues : {', '.join(ECRITURES)})")
        try:
            convertisseur(c["dialecte"], c["ecriture"])
        except ValueError as e:
            raise ErreurProjet(str(e)) from None
        connus = {f.name for f in fields(ReglagesDecoupage)}
        inconnus = set(c["decoupage"]) - connus
        if inconnus:
            raise ErreurProjet(f"réglages de découpage inconnus : {sorted(inconnus)} "
                               f"(connus : {sorted(connus)})")
        inconnus = set(c["entrainement"]) - set(ENTRAINEMENT)
        if inconnus:
            raise ErreurProjet(f"réglages d'entraînement inconnus : {sorted(inconnus)} "
                               f"(connus : {sorted(ENTRAINEMENT)})")

    # --- chemins ------------------------------------------------------------
    def chemin(self, *parties: str) -> str:
        return os.path.join(self.dossier, *parties)

    @property
    def dossier_clips(self) -> str:
        return self.chemin("clips")

    @property
    def dossier_dataset(self) -> str:
        return self.chemin("dataset", self.config["architecture"])

    @property
    def sample_rate(self) -> int:
        return int(self.config["sample_rate"])

    @property
    def reglages_decoupage(self) -> ReglagesDecoupage:
        return ReglagesDecoupage(**self.config["decoupage"])

    @property
    def reglages_entrainement(self) -> dict:
        return {**ENTRAINEMENT, **self.config["entrainement"]}

    # --- script et sessions -------------------------------------------------
    def phrases(self) -> list[PhraseScript]:
        """Phrases du script, phonèmes calculés (et comparés à la colonne s'il y en a une)."""
        chemin = self.chemin(self.config["script"])
        if not os.path.exists(chemin):
            raise ErreurProjet(f"script introuvable : {chemin}")
        with open(chemin, encoding="utf-8") as f:
            lignes = list(csv.DictReader(f, delimiter="\t"))
        if not lignes:
            raise ErreurProjet(f"{chemin} ne contient aucune phrase")
        colonne = "arabizi" if self.config["ecriture"] == "arabizi" else "texte_arabe"
        manquantes = {"id", colonne} - set(lignes[0])
        if manquantes:
            raise ErreurProjet(f"{chemin} : colonnes manquantes {sorted(manquantes)}")
        phonemize = convertisseur(self.config["dialecte"], self.config["ecriture"])
        phrases, vus, erreurs = [], set(), []
        for n, l in enumerate(lignes, start=2):
            pid = (l.get("id") or "").strip()
            if not pid or pid in vus:
                erreurs.append(f"ligne {n} : id vide ou en double ({pid!r})")
                continue
            vus.add(pid)
            try:
                calcules = " ".join(phonemize(l[colonne]))
            except ValueError as e:
                erreurs.append(f"{pid} : {e}")
                continue
            ecrits = (l.get("phonemes") or "").strip()
            if ecrits and ecrits != calcules:
                erreurs.append(f"{pid} : colonne phonemes périmée ({ecrits!r} ≠ {calcules!r})")
                continue
            arabizi = l.get("arabizi", "") if colonne == "arabizi" else ""
            phrases.append(PhraseScript(pid, arabizi, calcules, l.get("texte_arabe", "")))
        if erreurs:
            raise ErreurProjet("script invalide :\n  " + "\n  ".join(erreurs))
        return phrases

    def sessions(self, phrases: list[PhraseScript]) -> list[SessionProjet]:
        """Sessions résolues ; elles doivent couvrir tout le script, dans l'ordre."""
        index = {p.id: i for i, p in enumerate(phrases)}
        resultat, attendu = [], 0
        if not self.config["sessions"]:
            raise ErreurProjet("aucune session déclarée dans voix.json")
        for s in self.config["sessions"]:
            try:
                premiere, derniere = s["phrases"]
                debut, fin = index[premiere], index[derniere] + 1
            except (KeyError, ValueError, TypeError):
                raise ErreurProjet(f"session mal décrite dans voix.json : {s} "
                                   '(attendu : {"fichier": ..., "phrases": [première, dernière]})') from None
            if debut != attendu or fin <= debut:
                raise ErreurProjet(f"session {s['fichier']} : les sessions doivent couvrir "
                                   "le script dans l'ordre, sans trou ni chevauchement")
            resultat.append(SessionProjet(self.chemin(s["fichier"]), debut, fin))
            attendu = fin
        if attendu != len(phrases):
            raise ErreurProjet(f"les sessions couvrent {attendu} phrases sur {len(phrases)}")
        return resultat
