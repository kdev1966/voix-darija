"""Faux CLI Kaggle pour les tests : état dans le JSON désigné par FAUX_KAGGLE_ETAT.

Clés de l'état : connecte, compte, dataset (None ou {"version": n}), noyau
(statut Kaggle ou None), echec, journal (liste de lignes), push_erreur,
sorties (noms de fichiers produits par le run), appels (journal des appels).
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
    if etat.get("dataset") is None:
        # Comme Kaggle : 403 pour un dataset privé absent.
        print("403 Client Error: Forbidden for url: https://api.kaggle.com/v1/x", file=sys.stderr)
        fin(1)
    print(json.dumps({"status": "ready", "current_version_number": etat["dataset"]["version"]}))
elif commande == ["datasets", "create"]:
    etat["dataset"] = {"version": 1}
elif commande == ["datasets", "version"]:
    etat["dataset"]["version"] += 1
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
    etat["noyau"] = "QUEUED"
    print("Kernel version 1 successfully pushed.  Please check progress at https://k/x")
elif commande == ["kernels", "list"]:
    print("ref  title  author")
elif commande == ["kernels", "logs"]:
    print("\n".join(etat.get("journal", [])))
elif commande == ["kernels", "output"]:
    dest = args[args.index("-p") + 1]
    motif = re.compile(args[args.index("--file-pattern") + 1])
    for nom in etat.get("sorties", []):
        if motif.match(nom):
            with open(os.path.join(dest, nom), "w") as f:
                f.write("x")
else:
    print(f"commande inconnue du faux kaggle : {args}", file=sys.stderr)
    fin(2)
fin(0)
