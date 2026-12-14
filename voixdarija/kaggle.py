"""Entraînement sur Kaggle par son CLI officiel (paquet `kaggle` >= 2).

Le CLI s'installe à part, dans .venv à la racine du dépôt (il demande
Python 3.10+, l'outil voix reste en Python 3.9 sans dépendance) :

    /usr/local/bin/python3.12 -m venv .venv
    .venv/bin/pip install kaggle six
    .venv/bin/kaggle auth login        # une fois, dans le navigateur (OAuth)

Sur Kaggle, pour une voix <nom> du compte <compte> :
- dataset privé  <compte>/voix-darija-<nom>-donnees : metadata.csv,
  phoneme_id_map.json et les WAV à plat ;
- notebook privé <compte>/voix-darija-<nom> : GPU T4, Internet activé.
Chaque `voix entrainer` crée une nouvelle version de l'un et de l'autre.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass

from .projet import RACINE_DEPOT, ErreurProjet

ACCELERATEUR = "NvidiaTeslaT4"
CONNEXION = ("Kaggle : pas de connexion, ou connexion expirée. Se (re)connecter avec\n"
             f"  {os.path.join(RACINE_DEPOT, '.venv', 'bin', 'kaggle')} auth login --force\n"
             "(ou préciser le compte dans voix.json : \"kaggle\": {\"compte\": \"...\"})")
INSTALLATION = ("CLI Kaggle introuvable. L'installer dans le dépôt :\n"
                "  /usr/local/bin/python3.12 -m venv .venv\n"
                "  .venv/bin/pip install kaggle six\n"
                "  .venv/bin/kaggle auth login")
ETATS = {"queued": "en attente", "running": "en cours", "complete": "terminé",
         "error": "en échec", "cancelrequested": "annulation demandée",
         "cancelacknowledged": "annulé", "absent": "jamais lancé"}
EN_COURS = ("queued", "running", "cancelrequested")


class ErreurKaggle(ErreurProjet):
    """Échec d'un appel au CLI Kaggle (message destiné à l'utilisateur)."""


# --- appel du CLI -------------------------------------------------------------
def commande_cli() -> list[str]:
    """VOIX_KAGGLE (tests), sinon .venv/bin/kaggle du dépôt, sinon kaggle du PATH."""
    if os.environ.get("VOIX_KAGGLE"):
        return shlex.split(os.environ["VOIX_KAGGLE"])
    local = os.path.join(RACINE_DEPOT, ".venv", "bin", "kaggle")
    if os.path.exists(local):
        return [local]
    if shutil.which("kaggle"):
        return ["kaggle"]
    raise ErreurKaggle(INSTALLATION)


def non_connecte(texte: str) -> bool:
    indices = ("authentication required", "auth login", "unauthenticated",
               "could not find kaggle.json", "401 client error")
    return any(i in texte.lower() for i in indices)


def appeler(*args: str, verifier: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    r = subprocess.run(commande_cli() + list(args), capture_output=True, text=True, env=env)
    sortie = r.stdout + r.stderr
    if non_connecte(sortie):
        raise ErreurKaggle(CONNEXION)
    if verifier and (r.returncode != 0 or "push error" in sortie.lower()):
        fin = "\n  ".join(sortie.strip().splitlines()[-8:])
        raise ErreurKaggle(f"kaggle {' '.join(args[:2])} a échoué :\n  {fin}")
    return r


# --- identité ---------------------------------------------------------------
def verifier_connexion() -> None:
    """Lève ErreurKaggle(CONNEXION) si la connexion a expiré.

    Avec une connexion expirée, Kaggle répond « permission refusée » (403) sur
    un notebook ou un dataset privé, comme s'il n'existait pas : avant de
    conclure à l'absence, on vérifie donc qu'une requête simple passe.
    """
    appeler("kernels", "list", "--mine", "--page-size", "1")


def compte_connecte() -> str:
    r = appeler("config", "view", verifier=False)
    m = re.search(r"username:\s*(\S+)", r.stdout)
    if not m or m.group(1).lower() == "none":
        raise ErreurKaggle(CONNEXION)
    return m.group(1)


@dataclass(frozen=True)
class Cibles:
    compte: str
    nom: str

    @property
    def slug_dataset(self) -> str:
        return f"voix-darija-{self.nom}-donnees".lower()

    @property
    def slug_notebook(self) -> str:
        return f"voix-darija-{self.nom}".lower()

    @property
    def dataset(self) -> str:
        return f"{self.compte}/{self.slug_dataset}"

    @property
    def notebook(self) -> str:
        return f"{self.compte}/{self.slug_notebook}"

    @property
    def url(self) -> str:
        return f"https://www.kaggle.com/code/{self.notebook}"


# --- préparation locale -------------------------------------------------------
def lier(source: str, destination: str) -> None:
    """Lien physique (pas de copie des WAV), copie si impossible."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def preparer(dossier: str, dataset_local: str, cibles: Cibles, notebook: dict) -> tuple[str, str]:
    """Écrit dossier/donnees (dataset, à plat) et dossier/notebook ; rend leurs chemins."""
    donnees = os.path.join(dossier, "donnees")
    code = os.path.join(dossier, "notebook")
    for d in (donnees, code):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
    for nom in ("metadata.csv", "phoneme_id_map.json"):
        lier(os.path.join(dataset_local, nom), os.path.join(donnees, nom))
    wav = os.path.join(dataset_local, "wav")
    for nom in sorted(os.listdir(wav)):
        if nom.endswith(".wav"):
            lier(os.path.join(wav, nom), os.path.join(donnees, nom))
    ecrire_json(os.path.join(donnees, "dataset-metadata.json"), {
        "title": cibles.slug_dataset,
        "id": cibles.dataset,
        "licenses": [{"name": "unknown"}],
    })
    fichier = f"{cibles.slug_notebook}.ipynb"
    ecrire_json(os.path.join(code, fichier), notebook)
    ecrire_json(os.path.join(code, "kernel-metadata.json"), {
        "id": cibles.notebook,
        "title": cibles.slug_notebook,
        "code_file": fichier,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [cibles.dataset],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    })
    return donnees, code


def ecrire_json(chemin: str, contenu) -> None:
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(contenu, f, ensure_ascii=False, indent=1)
        f.write("\n")


# --- dataset ----------------------------------------------------------------
def etat_dataset(dataset: str) -> dict | None:
    """{"status": ..., "current_version_number": ...}, ou None s'il n'existe pas."""
    r = appeler("datasets", "status", dataset, "--format", "json", verifier=False)
    if r.returncode != 0:
        # Kaggle répond 403 (et non 404) pour un dataset privé qui n'existe pas.
        if re.search(r"40[34] client error|not found|forbidden|permission", r.stdout + r.stderr, re.I):
            verifier_connexion()
            return None
        appeler("datasets", "status", dataset, "--format", "json")  # lève avec le message
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ErreurKaggle(f"réponse inattendue de kaggle datasets status : {r.stdout!r}") from None


def envoyer_donnees(donnees: str, dataset: str, message: str,
                    attente_max_s: float = 1800, pause_s: float = 10) -> int:
    """Crée ou versionne le dataset (privé), attend qu'il soit prêt ; rend sa version."""
    avant = etat_dataset(dataset)
    if avant is None:
        appeler("datasets", "create", "-p", donnees, "-q", "-t", "-r", "skip")
        version_avant = 0
    else:
        appeler("datasets", "version", "-p", donnees, "-m", message, "-q", "-t", "-r", "skip")
        version_avant = int(avant.get("current_version_number") or 0)
    limite = time.time() + attente_max_s
    while True:
        etat = etat_dataset(dataset)
        if etat and etat.get("status") == "error":
            raise ErreurKaggle(f"Kaggle n'a pas pu traiter le dataset {dataset}")
        version = int((etat or {}).get("current_version_number") or 0)
        if etat and etat.get("status") == "ready" and version > version_avant:
            return version
        if time.time() > limite:
            raise ErreurKaggle(f"dataset {dataset} toujours pas prêt après "
                               f"{attente_max_s / 60:.0f} min : relancer plus tard")
        time.sleep(pause_s)


# --- notebook ---------------------------------------------------------------
def etat_notebook(notebook: str) -> tuple[str, str]:
    """(état, message d'échec) ; état parmi les clés de ETATS ou « inconnu: … »."""
    r = appeler("kernels", "status", notebook, verifier=False)
    sortie = r.stdout + r.stderr
    if r.returncode != 0:
        if re.search(r"40[34] client error|not found|forbidden|permission .* was denied", sortie, re.I):
            verifier_connexion()
            return "absent", ""
        appeler("kernels", "status", notebook)  # lève avec le message
    m = re.search(r'has status "([^"]+)"', sortie)
    brut = (m.group(1) if m else sortie.strip()).split(".")[-1].lower().replace("_", "")
    echec = re.search(r'Failure message: "(.*)"', sortie)
    return (brut if brut in ETATS else f"inconnu: {brut}"), (echec.group(1) if echec else "")


def lancer(dossier_notebook: str) -> str:
    r = appeler("kernels", "push", "-p", dossier_notebook, "--accelerator", ACCELERATEUR)
    return r.stdout.strip()


def reparer_accents(texte: str) -> str:
    """Le CLI rend parfois l'UTF-8 lu comme du Latin-1 (« prÃ©paration »)."""
    try:
        return texte.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return texte


def journal(notebook: str, en_cours: bool = False, duree_flux_s: float = 30) -> list[str]:
    """Lignes du journal du dernier run.

    Pendant un run, `kernels logs` sans option ne renvoie rien : seul le mode
    flux (-f) donne le journal, rejoué depuis le début. On le lit alors
    pendant `duree_flux_s` secondes avant de l'interrompre.
    """
    if not en_cours:
        r = appeler("kernels", "logs", notebook, verifier=False)
        return reparer_accents(r.stdout).splitlines() if r.returncode == 0 else []
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    with tempfile.TemporaryFile() as sortie:
        proc = subprocess.Popen(commande_cli() + ["kernels", "logs", "-f", notebook],
                                stdout=sortie, stderr=subprocess.DEVNULL, env=env)
        try:
            proc.wait(timeout=duree_flux_s)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        sortie.seek(0)
        texte = sortie.read().decode("utf-8", "replace")
    return reparer_accents(texte).splitlines()


def telecharger(notebook: str, destination: str, motif: str) -> list[str]:
    os.makedirs(destination, exist_ok=True)
    appeler("kernels", "output", notebook, "-p", destination, "--file-pattern", motif, "-o")
    return sorted(os.path.relpath(os.path.join(d, f), destination)
                  for d, _, fichiers in os.walk(destination) for f in fichiers)
