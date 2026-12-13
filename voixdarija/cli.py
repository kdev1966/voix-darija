"""Commande `voix` : préparer et entraîner des voix darija.

    voix nouveau  <nom> --locuteur "Prénom"   créer un projet de voix
    voix verifier <nom>                       contrôler script et enregistrements
    voix decouper <nom>                       découper les sessions en clips
    voix ecouter  <nom>                       page d'écoute des clips suspects
    voix dataset  <nom>                       dataset pour l'architecture du projet
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

from . import __version__
from .architectures import piper
from .clips import decouper_sessions, lire_decoupage
from .ecoute import page_ecoute
from .projet import ARCHITECTURES, ErreurProjet, Projet, racine_voix
from .verification import verifier_session

SYMBOLES = {"info": "ℹ️ ", "alerte": "⚠️ ", "erreur": "❌"}


def exiger_ffmpeg() -> None:
    absents = [o for o in ("ffmpeg", "ffprobe") if not shutil.which(o)]
    if absents:
        raise ErreurProjet(f"outil(s) introuvable(s) : {', '.join(absents)} "
                           "(installer ffmpeg, par exemple avec Homebrew : brew install ffmpeg)")


def cmd_nouveau(a: argparse.Namespace) -> int:
    projet = Projet.creer(a.nom, a.locuteur, a.dialecte, a.architecture)
    print(f"Projet créé : {projet.dossier}")
    print("Ensuite :")
    print(f"  1. compléter {projet.chemin('script.tsv')} (colonnes id, texte_arabe, arabizi)")
    print(f"  2. déposer les sessions dans {projet.chemin('enregistrements')}/")
    print(f"  3. les déclarer dans {projet.chemin('voix.json')} :")
    print('     "sessions": [{"fichier": "enregistrements/session-01.m4a", '
          '"phrases": ["<premier id>", "<dernier id>"]}]')
    print(f"  4. voix verifier {projet.nom}")
    return 0


def cmd_verifier(a: argparse.Namespace) -> int:
    exiger_ffmpeg()
    projet = Projet.charger(a.nom)
    phrases = projet.phrases()
    sessions = projet.sessions(phrases)
    print(f"Script : {len(phrases)} phrases, phonèmes calculés sans erreur "
          f"(dialecte {projet.config['dialecte']}).")
    bloquant = False
    for s in sessions:
        print(f"\n{os.path.relpath(s.fichier, projet.dossier)} — phrases "
              f"{phrases[s.debut].id} à {phrases[s.fin - 1].id}")
        if not os.path.exists(s.fichier):
            print(f"  {SYMBOLES['erreur']} fichier introuvable")
            bloquant = True
            continue
        r = verifier_session(s.fichier, s.fin - s.debut, projet.reglages_decoupage)
        print(f"  {r.format}, {r.duree_s:.1f} s, pic {r.pic_db:.1f} dBFS, "
              f"bruit {r.bruit_db:.1f} dBFS, {r.rafales} blocs de parole "
              f"pour {r.phrases} phrases")
        for niveau, texte in r.messages:
            print(f"  {SYMBOLES[niveau]} {texte}")
        if not r.messages:
            print("  ✅ rien à signaler")
        bloquant |= r.bloquant
    print("\n" + ("❌ À corriger avant le découpage." if bloquant
                  else f"✅ Prêt pour : voix decouper {projet.nom}"))
    return 1 if bloquant else 0


def cmd_decouper(a: argparse.Namespace) -> int:
    exiger_ffmpeg()
    projet = Projet.charger(a.nom)
    phrases = projet.phrases()
    sessions = [(s.fichier, s.debut, s.fin) for s in projet.sessions(phrases)]
    absents = [f for f, _, _ in sessions if not os.path.exists(f)]
    if absents:
        raise ErreurProjet("enregistrement(s) introuvable(s) :\n  " + "\n  ".join(absents))
    if os.path.isdir(projet.dossier_clips):
        shutil.rmtree(projet.dossier_clips)
    contenu = decouper_sessions(phrases, sessions, projet.dossier_clips, projet.sample_rate,
                                projet.reglages_decoupage, generateur=f"voix decouper {projet.nom}")
    parole = sum(p["parole_s"] for p in contenu["phrases"])
    suspects = [p for p in contenu["phrases"] if p["alertes"]]
    print(f"{len(contenu['phrases'])} clips dans {projet.dossier_clips}/wav, "
          f"{parole:.0f} s de parole ({parole / 60:.1f} min).")
    if suspects:
        print(f"⚠️  {len(suspects)} clips à écouter :")
        for p in suspects:
            print(f"   {p['id']} : {', '.join(p['alertes'])}")
    print(f"Rapport : {os.path.join(projet.dossier_clips, 'rapport-decoupage.md')}")
    print(f"Ensuite : voix ecouter {projet.nom}, puis voix dataset {projet.nom}")
    return 0


def clips_a_jour(projet: Projet, phrases) -> dict:
    """decoupage.json du projet, après avoir vérifié qu'il correspond au script."""
    try:
        decoupage = lire_decoupage(projet.dossier_clips)
    except FileNotFoundError:
        raise ErreurProjet(f"aucun clip : lancer d'abord voix decouper {projet.nom}") from None
    if [p["id"] for p in decoupage["phrases"]] != [p.id for p in phrases]:
        raise ErreurProjet(f"les clips ne correspondent plus au script : "
                           f"relancer voix decouper {projet.nom}")
    return decoupage


def cmd_ecouter(a: argparse.Namespace) -> int:
    projet = Projet.charger(a.nom)
    phrases = projet.phrases()
    decoupage = clips_a_jour(projet, phrases)
    chemin = projet.chemin("ecoute.html")
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(page_ecoute(projet.nom, phrases, decoupage, projet.dossier, projet.dossier_clips))
    print(f"Page d'écoute : {chemin}")
    if not a.sans_ouvrir and sys.platform == "darwin":
        subprocess.run(["open", chemin], check=False)
    return 0


def cmd_dataset(a: argparse.Namespace) -> int:
    projet = Projet.charger(a.nom)
    phrases = projet.phrases()
    clips_a_jour(projet, phrases)
    architecture = projet.config["architecture"]
    if architecture != "piper":
        raise ErreurProjet(f"architecture {architecture!r} pas encore prise en charge")
    resume = piper.ecrire_dataset(phrases, projet.dossier_clips, projet.dossier_dataset)
    print(f"Dataset {architecture} : {resume['phrases']} phrases, {resume['symboles']} symboles "
          f"(PAD/BOS/EOS inclus) dans {projet.dossier_dataset}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voix", description="Préparer et entraîner des voix darija.")
    p.add_argument("--version", action="version", version=f"voix {__version__}")
    sous = p.add_subparsers(dest="commande", required=True, metavar="commande")

    n = sous.add_parser("nouveau", help="créer un projet de voix")
    n.add_argument("nom")
    n.add_argument("--locuteur", required=True, help="nom de la personne enregistrée")
    n.add_argument("--dialecte", default="tunisien")
    n.add_argument("--architecture", default="piper", choices=ARCHITECTURES)
    n.set_defaults(fonction=cmd_nouveau)

    for nom, aide, fonction in (
            ("verifier", "contrôler le script et les enregistrements", cmd_verifier),
            ("decouper", "découper les sessions en clips (une phrase par fichier)", cmd_decouper),
            ("ecouter", "ouvrir la page d'écoute des clips", cmd_ecouter),
            ("dataset", "construire le dataset d'entraînement", cmd_dataset)):
        c = sous.add_parser(nom, help=aide)
        c.add_argument("nom", help=f"projet de voix (dossier dans {racine_voix()})")
        if nom == "ecouter":
            c.add_argument("--sans-ouvrir", action="store_true", help="ne pas ouvrir le navigateur")
        c.set_defaults(fonction=fonction)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.fonction(args)
    except ErreurProjet as e:
        print(f"❌ {e}", file=sys.stderr)
        return 1
