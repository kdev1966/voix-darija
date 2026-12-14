"""Commande `voix` : préparer et entraîner des voix darija.

    voix nouveau  <nom> --locuteur "Prénom"   créer un projet de voix
    voix verifier <nom>                       contrôler script et enregistrements
    voix decouper <nom>                       découper les sessions en clips
    voix ecouter  <nom>                       page d'écoute des clips suspects
    voix dataset  <nom>                       dataset pour l'architecture du projet
    voix entrainer <nom> [--reprendre]        envoyer et lancer (ou reprendre) l'entraînement sur Kaggle
    voix enchainer <nom>                      un passage : suivre, récupérer, reprendre ou s'arrêter
    voix suivre   <nom>                       état du run Kaggle et derniers bilans
    voix recuperer <nom>                      rapatrier le modèle dans voix/<nom>/modeles/
    voix tester   <nom> ["texte arabizi" ...] faire parler le modèle, en local (ONNX Runtime)
    voix importer <nom> --format F --source D importer un corpus déjà découpé (ex. TunArTTS)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

from . import __version__
from . import enchainement, kaggle
from .architectures import piper
from .clips import decouper_sessions, lire_decoupage
from .ecoute import page_ecoute
from .projet import ARCHITECTURES, RACINE_DEPOT, ErreurProjet, Projet, racine_voix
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


def refuser_si_importe(projet: Projet) -> None:
    if projet.config.get("source"):
        raise ErreurProjet(f"{projet.nom} est un corpus importé ({projet.config['source'].get('nom')}) : "
                           f"ses clips sont déjà découpés, passer à voix ecouter / dataset {projet.nom}")


def cmd_verifier(a: argparse.Namespace) -> int:
    exiger_ffmpeg()
    projet = Projet.charger(a.nom)
    refuser_si_importe(projet)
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
    refuser_si_importe(projet)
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


def cibles_kaggle(projet: Projet, exiger: bool = True) -> kaggle.Cibles:
    compte = projet.config["kaggle"].get("compte") or ""
    if not compte:
        try:
            compte = kaggle.compte_connecte()
        except kaggle.ErreurKaggle:
            if exiger:
                raise
            compte = "compte-kaggle"
    return kaggle.Cibles(compte, projet.nom)


def nom_voix(projet: Projet) -> str:
    return f"darija-{projet.nom}"


def cmd_entrainer(a: argparse.Namespace) -> int:
    projet = Projet.charger(a.nom)
    if projet.config["architecture"] != "piper":
        raise ErreurProjet(f"architecture {projet.config['architecture']!r} pas encore prise en charge")
    reglages = projet.reglages_entrainement
    if a.epochs:
        reglages["epochs"] = a.epochs
    if a.lot:
        reglages["lot"] = a.lot
    cibles = cibles_kaggle(projet, exiger=not a.preparer)
    if not a.preparer:
        etat, _ = kaggle.etat_notebook(cibles.notebook)
        if etat in kaggle.EN_COURS:
            raise ErreurProjet(f"un entraînement est déjà {kaggle.ETATS[etat]} pour {projet.nom} : "
                               f"voix suivre {projet.nom} (ou l'arrêter sur {cibles.url})")
    if a.reprendre or a.checkpoint:
        ckpt = os.path.abspath(a.checkpoint) if a.checkpoint else dernier_checkpoint(projet)
        if not os.path.isfile(ckpt):
            raise ErreurProjet(f"checkpoint introuvable : {ckpt}")
        reprendre(projet, cibles, reglages, os.path.dirname(ckpt), ckpt, seulement_preparer=a.preparer)
        return 0
    phrases = projet.phrases()
    clips_a_jour(projet, phrases)
    if not a.preparer:
        reglages = reglages_selon_quota(reglages)
    resume = piper.ecrire_dataset(phrases, projet.dossier_clips, projet.dossier_dataset)
    notebook = piper.notebook_kaggle(nom_voix(projet), resume["phrases"], projet.sample_rate, reglages)
    dossier = projet.chemin("kaggle")
    donnees, code = kaggle.preparer(dossier, projet.dossier_dataset, cibles, notebook)
    print(f"Préparé dans {dossier} : {resume['phrases']} phrases, {reglages['epochs']} epochs, "
          f"lots de {reglages['lot']}.")
    if a.preparer:
        print("Rien n'est envoyé (--preparer).")
        return 0
    print(f"Envoi des données vers le dataset privé {cibles.dataset}…", flush=True)
    version = kaggle.envoyer_donnees(donnees, cibles.dataset,
                                     f"voix entrainer {projet.nom}, {resume['phrases']} phrases")
    print(f"  version {version} prête.")
    print(f"Lancement du notebook {cibles.notebook} (GPU T4)…", flush=True)
    sortie = kaggle.lancer(code)
    if sortie:
        print("  " + sortie.splitlines()[-1])
    kaggle.ecrire_json(os.path.join(dossier, "lancement.json"), {
        "date": datetime.now().isoformat(timespec="seconds"),
        "notebook": cibles.notebook, "dataset": cibles.dataset, "version_dataset": version,
        "accelerateur": kaggle.ACCELERATEUR, "phrases": resume["phrases"], "reglages": reglages,
    })
    print(f"Lancé : {cibles.url}")
    print(f"Ensuite : voix suivre {projet.nom} [--attendre], puis voix recuperer {projet.nom}")
    return 0


# --- reprise et enchaînement ------------------------------------------------
def lire_json(chemin: str) -> dict | None:
    if not os.path.exists(chemin):
        return None
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def nom_checkpoint(projet: Projet) -> str:
    return f"{nom_voix(projet)}-last.ckpt"


def dernier_checkpoint(projet: Projet) -> str:
    """<voix>-last.ckpt du modèle le plus récent de modeles/ (dossiers datés)."""
    dossier = projet.chemin("modeles")
    nom = nom_checkpoint(projet)
    candidats = sorted(d for d in (os.listdir(dossier) if os.path.isdir(dossier) else [])
                       if os.path.isfile(os.path.join(dossier, d, nom)))
    if not candidats:
        raise ErreurProjet(f"aucun {nom} dans {dossier} : "
                           f"voix recuperer {projet.nom} --avec-checkpoint")
    return os.path.join(dossier, candidats[-1], nom)


class QuotaInsuffisant(ErreurProjet):
    """Trop peu de quota GPU Kaggle pour une session utile : attendre le renouvellement."""


def reglages_selon_quota(reglages: dict) -> dict:
    """Réglages dont la durée de session tient dans le quota GPU restant.

    Une session coupée par le quota hebdomadaire de Kaggle s'arrête sans
    sortie : ni modèle, ni checkpoint, ni metriques.json. On ramène donc
    duree_max_h à « quota restant - marge » (au quart d'heure inférieur), et
    on refuse de lancer en dessous de session_min_h.
    """
    ajustes = dict(reglages)
    quota = kaggle.quota_gpu()
    if quota is None:
        print(f"Quota GPU inconnu : session de {ajustes['duree_max_h']} h au plus.")
        return ajustes
    dispo = math.floor((quota.restant_h - float(reglages["marge_quota_h"])) * 4) / 4
    if dispo < float(reglages["session_min_h"]):
        raise QuotaInsuffisant(
            f"quota GPU Kaggle insuffisant : {quota.restant_h:.1f} h restantes cette semaine "
            f"(il faut {reglages['session_min_h']} h + {reglages['marge_quota_h']} h de marge) ; "
            f"renouvellement le {quota.renouvellement or '?'}")
    if dispo < float(reglages["duree_max_h"]):
        ajustes["duree_max_h"] = dispo
        print(f"Quota GPU : {quota.restant_h:.1f} h restantes, session ramenée à {dispo} h.")
    else:
        print(f"Quota GPU : {quota.restant_h:.1f} h restantes, session de {ajustes['duree_max_h']} h.")
    return ajustes


def reprendre(projet: Projet, cibles: kaggle.Cibles, reglages: dict, dossier_modele: str,
              ckpt: str | None, seulement_preparer: bool = False, telecharger_ckpt: bool = False) -> None:
    """Relance le notebook depuis le checkpoint du modèle rapatrié dans `dossier_modele`.

    Seul le dataset de reprise (checkpoint, historique) est envoyé, et seulement
    s'il ne contient pas déjà cette session ; le dataset audio, déjà sur Kaggle,
    est réutilisé tel quel (ni l'audio ni le script ne sont donc nécessaires :
    la reprise tourne aussi sur une machine qui n'a que le dépôt).
    Sans `ckpt`, avec `telecharger_ckpt`, le checkpoint n'est téléchargé
    depuis la sortie du notebook que s'il faut l'envoyer.
    """
    chemin_metriques = os.path.join(dossier_modele, "metriques.json")
    metriques = lire_json(chemin_metriques) or {}
    lancement = lire_json(os.path.join(dossier_modele, "lancement.json")) or {}
    phrases = metriques.get("phrases") or lancement.get("phrases")
    if not phrases:
        raise ErreurProjet(f"nombre de phrases inconnu : ni metriques.json ni lancement.json "
                           f"dans {dossier_modele}")
    if metriques.get("fin"):
        session = metriques["fin"]
    elif ckpt:
        session = f"{os.path.getsize(ckpt)}-{int(os.path.getmtime(ckpt))}"
    else:
        raise ErreurProjet(f"session inconnue : pas de metriques.json dans {dossier_modele}")
    if not seulement_preparer:
        reglages = reglages_selon_quota(reglages)
    notebook = piper.notebook_kaggle(nom_voix(projet), int(phrases), projet.sample_rate,
                                     reglages, reprendre=True)
    dossier = projet.chemin("kaggle")
    code = kaggle.preparer_notebook(dossier, cibles, notebook, reprise=True)
    if seulement_preparer:
        kaggle.preparer_reprise(dossier, cibles, ckpt, nom_checkpoint(projet),
                                chemin_metriques if metriques else None, session)
        print(f"Reprise préparée dans {dossier} depuis {ckpt}. Rien n'est envoyé (--preparer).")
        return
    if kaggle.etat_dataset(cibles.dataset) is None:
        raise ErreurProjet(f"dataset {cibles.dataset} absent de Kaggle : lancer d'abord "
                           f"voix entrainer {projet.nom} sans --reprendre")
    if kaggle.session_reprise(cibles.reprise) == session:
        print(f"Checkpoint de cette session déjà dans {cibles.reprise} : pas de nouvel envoi.")
        version = None
    else:
        if ckpt is None and telecharger_ckpt:
            print("Téléchargement du checkpoint (~800 Mo)…", flush=True)
            kaggle.telecharger(cibles.notebook, dossier_modele, r".*-last\.ckpt$")
            ckpt = os.path.join(dossier_modele, nom_checkpoint(projet))
        if not ckpt or not os.path.isfile(ckpt):
            raise ErreurProjet(f"pas de {nom_checkpoint(projet)} dans la sortie du notebook : "
                               "garder_checkpoint doit rester vrai pour reprendre")
        reprise = kaggle.preparer_reprise(dossier, cibles, ckpt, nom_checkpoint(projet),
                                          chemin_metriques if metriques else None, session)
        print(f"Envoi du checkpoint ({os.path.getsize(ckpt) / 2**20:.0f} Mo) vers le dataset "
              f"privé {cibles.reprise}…", flush=True)
        version = kaggle.envoyer_donnees(reprise, cibles.reprise,
                                         f"voix entrainer {projet.nom} --reprendre, session {session}")
        print(f"  version {version} prête.")
    print(f"Reprise du notebook {cibles.notebook} (GPU T4)…", flush=True)
    sortie = kaggle.lancer(code)
    if sortie:
        print("  " + sortie.splitlines()[-1])
    faites = (metriques.get("sessions") or [{}])[-1].get("epochs_faites")
    kaggle.ecrire_json(os.path.join(dossier, "lancement.json"), {
        "date": datetime.now().isoformat(timespec="seconds"),
        "notebook": cibles.notebook, "dataset": cibles.dataset, "reprise": cibles.reprise,
        "version_reprise": version, "session_reprise": session, "epochs_deja_faites": faites,
        "accelerateur": kaggle.ACCELERATEUR, "phrases": int(phrases), "reglages": reglages,
    })
    print(f"Repris : {cibles.url}" + (f" (depuis l'epoch {faites})" if faites else ""))


# Codes de sortie de `voix enchainer` (lus par le workflow GitHub Actions).
ENCHAINER_ATTENTE = 0     # run en cours, ou session relancée
ENCHAINER_FINI = 2        # cible atteinte ou val_mel stable : ne plus relancer
ENCHAINER_ECHEC = 3       # run Kaggle en échec, ou session bloquée : à examiner


def cmd_enchainer(a: argparse.Namespace) -> int:
    projet = Projet.charger(a.nom)
    cibles = cibles_kaggle(projet)
    reglages = projet.reglages_entrainement
    etat, echec = kaggle.etat_notebook(cibles.notebook)
    print(f"[{time.strftime('%Y-%m-%d %H:%M')}] {cibles.notebook} : {kaggle.ETATS.get(etat, etat)}",
          flush=True)
    if etat in kaggle.EN_COURS:
        for ligne in bilans(kaggle.journal(cibles.notebook, en_cours=etat == "running"))[-1:]:
            print("  " + ligne)
        return ENCHAINER_ATTENTE
    if etat == "absent":
        raise ErreurProjet(f"aucun run pour {projet.nom} : lancer la première session "
                           f"avec voix entrainer {projet.nom}")
    horodatage = datetime.now().strftime("%Y%m%d-%H%M")
    if etat != "complete":
        destination = projet.chemin("modeles", f"{horodatage}-echec")
        kaggle.telecharger(cibles.notebook, destination, r".*\.(log|json)$")
        print(f"Run {kaggle.ETATS.get(etat, etat)}" + (f" : {echec}" if echec else "")
              + f". Journaux dans {destination}. Enchaînement arrêté.")
        return ENCHAINER_ECHEC
    destination = projet.chemin("modeles", horodatage)
    kaggle.telecharger(cibles.notebook, destination, r".*\.(log|json)$")
    metriques = lire_json(os.path.join(destination, "metriques.json"))
    if metriques is None:
        raise ErreurProjet("la sortie du notebook n'a pas de metriques.json (notebook antérieur "
                           f"à la reprise ?) : voix recuperer {projet.nom} --avec-checkpoint, "
                           f"puis voix entrainer {projet.nom} --reprendre")
    decision = enchainement.decider(metriques, int(reglages["epochs"]),
                                    float(reglages["progres_min_val_mel"]),
                                    int(reglages["patience_sessions"]))
    print(f"Session {len(metriques.get('sessions', []))} terminée : {decision.raison}.")
    if decision.suite in (enchainement.CIBLE, enchainement.PLATEAU):
        print(f"Enchaînement terminé. Modèle final : voix recuperer {projet.nom}")
        return ENCHAINER_FINI
    if decision.suite == enchainement.BLOQUE:
        print("Enchaînement arrêté : à examiner avant de relancer.")
        return ENCHAINER_ECHEC
    try:
        reprendre(projet, cibles, reglages, destination, None, telecharger_ckpt=True)
    except QuotaInsuffisant as e:
        print(f"{e}. Nouvel essai au prochain passage.")
    return ENCHAINER_ATTENTE


def bilans(lignes: list[str]) -> list[str]:
    return [l.strip() for l in lignes if l.lstrip().startswith("[suivi")]


def cmd_suivre(a: argparse.Namespace) -> int:
    projet = Projet.charger(a.nom)
    cibles = cibles_kaggle(projet)
    deja_vus = 0
    while True:
        etat, echec = kaggle.etat_notebook(cibles.notebook)
        horodatage = time.strftime("%H:%M")
        print(f"[{horodatage}] {cibles.notebook} : {kaggle.ETATS.get(etat, etat)}", flush=True)
        if echec:
            print(f"  message de Kaggle : {echec}")
        if etat != "absent":
            lignes = kaggle.journal(cibles.notebook, en_cours=etat == "running")
            if a.journal:
                print("\n".join(lignes[-a.journal:]))
            else:
                nouveaux = bilans(lignes)
                a_montrer = nouveaux[deja_vus:] if a.attendre else nouveaux[-3:]
                for l in a_montrer:
                    print("  " + l)
                deja_vus = len(nouveaux)
        if not a.attendre or etat not in kaggle.EN_COURS:
            break
        time.sleep(a.intervalle)
    if etat == "complete":
        print(f"Terminé : voix recuperer {projet.nom}")
    elif etat == "error":
        print(f"Échec : voix recuperer {projet.nom} rapatrie les journaux pour le diagnostic.")
    return 0


def cmd_recuperer(a: argparse.Namespace) -> int:
    projet = Projet.charger(a.nom)
    cibles = cibles_kaggle(projet)
    etat, echec = kaggle.etat_notebook(cibles.notebook)
    if etat in kaggle.EN_COURS or etat == "absent":
        raise ErreurProjet(f"rien à récupérer : run {kaggle.ETATS.get(etat, etat)} "
                           f"(voix suivre {projet.nom})")
    lancement = {}
    chemin_lancement = projet.chemin("kaggle", "lancement.json")
    if os.path.exists(chemin_lancement):
        with open(chemin_lancement, encoding="utf-8") as f:
            lancement = json.load(f)
    date = datetime.fromisoformat(lancement["date"]) if lancement else datetime.now()
    reussi = etat == "complete"
    nom = date.strftime("%Y%m%d-%H%M") + ("" if reussi else "-echec")
    destination = projet.chemin("modeles", nom)
    if reussi:
        motif = r".*\.(onnx|json|log)$" if not a.avec_checkpoint else r".*\.(onnx|json|log|ckpt)$"
    else:
        motif = r".*\.log$"
    print(f"Téléchargement ({'modèle' if reussi else 'journaux'}) dans {destination}…", flush=True)
    fichiers = kaggle.telecharger(cibles.notebook, destination, motif)
    if lancement:
        kaggle.ecrire_json(os.path.join(destination, "lancement.json"), lancement)
    for f in fichiers:
        print(f"  {f:45s} {os.path.getsize(os.path.join(destination, f)) / 2**20:8.1f} Mo")
    if reussi:
        onnx = [f for f in fichiers if f.endswith(".onnx")]
        if not onnx:
            raise ErreurProjet("run terminé mais aucun .onnx dans la sortie : voir les journaux")
        print(f"Modèle : {os.path.join(destination, onnx[0])}")
        metriques = lire_json(os.path.join(destination, "metriques.json"))
        if metriques and metriques.get("sessions"):
            s = metriques["sessions"][-1]
            print(f"Sessions : {len(metriques['sessions'])}, epochs faites : {s.get('epochs_faites')}"
                  f"/{metriques.get('epochs_cible')}, meilleur val_mel : {s.get('val_mel_meilleur')}")
        if not a.avec_checkpoint:
            print(f"Pour reprendre : voix recuperer {projet.nom} --avec-checkpoint, "
                  f"puis voix entrainer {projet.nom} --reprendre")
    else:
        if echec:
            print(f"Message de Kaggle : {echec}")
        print("Run en échec : lire la fin des journaux ci-dessus avant de relancer.")
    return 0


def cmd_importer(a: argparse.Namespace) -> int:
    from .importation import importer
    exiger_ffmpeg()
    print(f"Import de {a.source} ({a.format})… conversion des WAV en mono 16 bits.", flush=True)
    projet, resume = importer(a.nom, a.format, a.source, a.locuteur)
    source = projet.config["source"]
    print(f"Projet {projet.dossier} : {resume['phrases']} phrases, "
          f"{resume['duree_s'] / 3600:.2f} h d'audio, écriture {projet.config['ecriture']}.")
    print(f"Licence : {source['licence']}")
    print(f"Ensuite : voix ecouter {projet.nom}, voix dataset {projet.nom}, voix entrainer {projet.nom}")
    return 0


def python_inference() -> str | None:
    """Python de .venv si l'interpréteur courant n'a pas onnxruntime."""
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        return None
    except ImportError:
        venv = os.path.join(RACINE_DEPOT, ".venv", "bin", "python")
        if os.path.exists(venv) and os.path.realpath(sys.executable) != os.path.realpath(venv):
            return venv
        raise ErreurProjet("onnxruntime introuvable : .venv/bin/pip install onnxruntime numpy "
                           "(voir le README)") from None


def cmd_tester(a: argparse.Namespace) -> int:
    from . import synthese
    projet = Projet.charger(a.nom)
    autre = python_inference()
    if autre:   # l'inférence tourne dans .venv (onnxruntime) ; le reste de l'outil en 3.9
        env = {**os.environ, "PYTHONPATH": RACINE_DEPOT, "PYTHONWARNINGS": "ignore"}
        return subprocess.run([autre, "-m", "voixdarija", *a.argv], env=env).returncode
    dossier = a.modele or synthese.dernier_modele(projet.chemin("modeles"))
    modele = synthese.charger_modele(dossier)
    if os.path.isfile(dossier):
        dossier = os.path.dirname(dossier)
    if a.textes:
        essais = [(f"essai-{i:02d}", t) for i, t in enumerate(a.textes, start=1)]
    else:   # phrases du script : comparables aux vrais clips
        essais = [(p.id, p.texte) for p in projet.phrases()[:a.script]]
    sortie = a.sortie or os.path.join(dossier, "essais")
    # Tous les textes sont vérifiés avant de synthétiser quoi que ce soit.
    prets = [(nom, texte, synthese.ids_texte(texte, projet.config["dialecte"], modele.id_map)[1])
             for nom, texte in essais]
    synth = synthese.Synthetiseur(modele)
    print(f"Modèle : {modele.onnx}")
    fichiers = []
    for nom, texte, ids in prets:
        echantillons, calcul = synth.synthetiser(ids, a.lent)
        chemin = os.path.join(sortie, f"{nom}.wav")
        synthese.ecrire_wav(chemin, echantillons, modele.sample_rate)
        duree = len(echantillons) / modele.sample_rate
        print(f"  {nom}  {duree:4.1f} s audio, {calcul:4.2f} s de calcul "
              f"({calcul / max(duree, 1e-6):.2f}× le temps réel)  {texte}")
        fichiers.append(chemin)
    print(f"WAV dans {sortie}")
    if not a.textes:
        print(f"Comparer avec les vrais clips : {os.path.join(projet.dossier_clips, 'wav')}")
    if a.ecouter and shutil.which("afplay"):
        for chemin in fichiers:
            print(f"♪ {os.path.basename(chemin)}", flush=True)
            subprocess.run(["afplay", chemin], check=False)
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

    e = sous.add_parser("entrainer", help="envoyer le dataset et lancer l'entraînement sur Kaggle")
    e.add_argument("nom")
    e.add_argument("--epochs", type=int, help="remplace entrainement.epochs de voix.json")
    e.add_argument("--lot", type=int, help="taille de lot, remplace entrainement.lot")
    e.add_argument("--preparer", action="store_true",
                   help="préparer voix/<nom>/kaggle/ sans rien envoyer")
    e.add_argument("--reprendre", action="store_true",
                   help="reprendre depuis le dernier <voix>-last.ckpt de modeles/ "
                        "(voix recuperer --avec-checkpoint) ; seul le checkpoint est envoyé")
    e.add_argument("--checkpoint", metavar="CKPT",
                   help="avec --reprendre : checkpoint précis (défaut : le plus récent)")
    e.set_defaults(fonction=cmd_entrainer)

    ch = sous.add_parser("enchainer",
                         help="un passage d'enchaînement : suivre ; si la session est finie, "
                              "récupérer et reprendre, ou s'arrêter (cible, val_mel stable)")
    ch.add_argument("nom")
    ch.set_defaults(fonction=cmd_enchainer)

    s = sous.add_parser("suivre", help="état du run Kaggle et derniers bilans")
    s.add_argument("nom")
    s.add_argument("--attendre", action="store_true", help="suivre jusqu'à la fin du run")
    s.add_argument("--intervalle", type=int, default=300, help="secondes entre deux points (--attendre)")
    s.add_argument("--journal", type=int, metavar="N", help="afficher les N dernières lignes du journal")
    s.set_defaults(fonction=cmd_suivre)

    r = sous.add_parser("recuperer", help="rapatrier le modèle (ou les journaux d'un échec)")
    r.add_argument("nom")
    r.add_argument("--avec-checkpoint", action="store_true",
                   help="télécharger aussi le dernier checkpoint (~800 Mo)")
    r.set_defaults(fonction=cmd_recuperer)

    i = sous.add_parser("importer", help="importer un corpus déjà découpé (une phrase par fichier)")
    i.add_argument("nom")
    i.add_argument("--format", required=True, choices=["tunartts"], help="format du corpus")
    i.add_argument("--source", required=True, help="dossier du corpus téléchargé")
    i.add_argument("--locuteur", help="nom du locuteur (défaut : celui du corpus)")
    i.set_defaults(fonction=cmd_importer)

    t = sous.add_parser("tester", help="faire parler le modèle (WAV), en local et hors ligne")
    t.add_argument("nom")
    t.add_argument("textes", nargs="*", metavar="texte",
                   help="phrases en arabizi ou en arabe vocalisé ; sans texte, "
                        "les premières phrases du script")
    t.add_argument("--script", type=int, default=3, metavar="N",
                   help="sans texte : nombre de phrases du script (3 par défaut)")
    t.add_argument("--modele", help="dossier ou .onnx (défaut : le plus récent de modeles/)")
    t.add_argument("--sortie", help="dossier des WAV (défaut : <modèle>/essais)")
    t.add_argument("--lent", type=float, metavar="X",
                   help="length_scale : >1 ralentit, <1 accélère (défaut : celui du modèle)")
    t.add_argument("--ecouter", action="store_true", help="jouer les WAV (afplay)")
    t.set_defaults(fonction=cmd_tester)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    args.argv = argv
    try:
        return args.fonction(args)
    except ErreurProjet as e:
        print(f"❌ {e}", file=sys.stderr)
        return 1
