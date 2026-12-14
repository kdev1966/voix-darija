"""Faux CLI Kaggle pour les tests : état dans le JSON désigné par FAUX_KAGGLE_ETAT.

Clés de l'état : connecte, compte, dataset (None ou {"version": n}), noyau
(statut Kaggle ou None), echec, journal (liste de lignes), push_erreur,
creation_erreur (refus de datasets create / version, code 0 comme Kaggle),
sorties (noms de fichiers produits par le run), contenus (nom -> texte de ces
fichiers, « x » par défaut), appels (journal des appels), quota_gpu_h
(heures GPU restantes cette semaine, 30 par défaut).
Dataset de reprise (id en « -reprise ») : clé reprise (None ou {"version": n,
"fichiers": [...], "session": ...}). Chaque push note ses dataset_sources dans
push_sources.
"""
import json
import os
import re
import sys

chemin = os.environ["FAUX_KAGGLE_ETAT"]
with open(chemin, encoding="utf-8") as f:
    etat = json.load(f)
args = sys.argv[1:]
etat.setdefault("appels", []).append(args)


def fin(code=0):
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(etat, f)
    sys.exit(code)


commande = args[:2]


def cle_dataset(ident):
    return "reprise" if ident.endswith("-reprise") else "dataset"


def dataset_envoye():
    """Clé et contenu du dossier envoyé par datasets create / version (-p)."""
    if etat.get("creation_erreur"):
        # Comme Kaggle : l'erreur est affichée, mais le code de sortie reste 0.
        print("Dataset creation error: " + etat["creation_erreur"])
        fin(0)
    dossier = args[args.index("-p") + 1]
    with open(os.path.join(dossier, "dataset-metadata.json"), encoding="utf-8") as f:
        cle = cle_dataset(json.load(f)["id"])
    contenu = {"fichiers": sorted(os.listdir(dossier))}
    if os.path.exists(os.path.join(dossier, "session.json")):
        with open(os.path.join(dossier, "session.json"), encoding="utf-8") as f:
            contenu["session"] = json.load(f)["session"]
    return cle, contenu

if etat.get("expire") and commande != ["config", "view"]:
    # Connexion expirée : Kaggle refuse l'accès aux ressources privées
    # comme si elles n'existaient pas, et demande l'authentification ailleurs.
    if commande in (["kernels", "status"], ["datasets", "status"]):
        print(f"Cannot access kernel '{args[2]}' (Permission 'kernels.get' was denied).")
        fin(1)
    print("Authentication required to call the Kaggle API.")
    fin(1)

if not etat.get("connecte", True):
    print("Authentication required to call the Kaggle API.")
    print("Recommended: log in with OAuth via a web-based authorization flow.\n    kaggle auth login")
    fin(1)

if commande == ["config", "view"]:
    print(f"Configuration values from /x\n- username: {etat['compte']}\n- auth_method: oauth")
elif commande == ["datasets", "status"]:
    cle = cle_dataset(args[2])
    if etat.get(cle) is None:
        # Comme Kaggle : 403 pour un dataset privé absent.
        print("403 Client Error: Forbidden for url: https://api.kaggle.com/v1/x", file=sys.stderr)
        fin(1)
    print(json.dumps({"status": "ready", "current_version_number": etat[cle]["version"]}))
elif commande == ["datasets", "create"]:
    cle, contenu = dataset_envoye()
    etat[cle] = {"version": 1, **contenu}
elif commande == ["datasets", "version"]:
    cle, contenu = dataset_envoye()
    etat[cle] = {**etat[cle], "version": etat[cle]["version"] + 1, **contenu}
    if "session" not in contenu:
        etat[cle].pop("session", None)
elif commande == ["datasets", "download"]:
    present = etat.get(cle_dataset(args[2]))
    if present is None:
        print("403 Client Error: Forbidden for url: https://api.kaggle.com/v1/x", file=sys.stderr)
        fin(1)
    fichier = args[args.index("-f") + 1]
    if fichier != "session.json" or "session" not in present:
        print("404 Client Error: Not Found", file=sys.stderr)
        fin(1)
    with open(os.path.join(args[args.index("-p") + 1], fichier), "w", encoding="utf-8") as f:
        json.dump({"session": present["session"]}, f)
elif commande == ["kernels", "status"]:
    if etat.get("noyau") is None:
        print("404 Client Error: Not Found", file=sys.stderr)
        fin(1)
    print(f'{args[2]} has status "KernelWorkerStatus.{etat["noyau"]}"')
    if etat.get("echec"):
        print(f'Failure message: "{etat["echec"]}"')
elif commande == ["kernels", "push"]:
    if etat.get("push_erreur"):
        print("Kernel push error: " + etat["push_erreur"])
        fin(0)
    with open(os.path.join(args[args.index("-p") + 1], "kernel-metadata.json"), encoding="utf-8") as f:
        etat.setdefault("push_sources", []).append(json.load(f)["dataset_sources"])
    etat["noyau"] = "QUEUED"
    print("Kernel version 1 successfully pushed.  Please check progress at https://k/x")
elif args[:1] == ["quota"]:
    restant = etat.get("quota_gpu_h", 30.0)
    print(json.dumps([{"resource": "GPU", "used": f"{30 - restant:.2f}h",
                       "remaining": f"{restant:.2f}h", "total": "30.00h",
                       "refreshAt": "2026-12-19T00:00:00+00:00"}]))
elif commande == ["kernels", "list"]:
    print("ref  title  author")
elif commande == ["kernels", "logs"]:
    print("\n".join(etat.get("journal", [])))
elif commande == ["kernels", "output"]:
    dest = args[args.index("-p") + 1]
    motif = re.compile(args[args.index("--file-pattern") + 1])
    for nom in etat.get("sorties", []):
        if motif.match(nom):
            with open(os.path.join(dest, nom), "w", encoding="utf-8") as f:
                f.write(etat.get("contenus", {}).get(nom, "x"))
else:
    print(f"commande inconnue du faux kaggle : {args}", file=sys.stderr)
    fin(2)
fin(0)
