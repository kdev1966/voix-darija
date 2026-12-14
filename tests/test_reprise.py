"""Reprise (`voix entrainer --reprendre`) et enchaînement (`voix enchainer`)
contre le faux CLI Kaggle, plus le workflow GitHub Actions qui les pilote.

Le projet de test n'a ni audio ni clips : comme sur le runner GitHub, la
reprise ne doit pas en avoir besoin.
"""
import json
import os
import re
import sys
import unittest

from tests.test_projet_cli import BaseProjet
from voixdarija import enchainement
from voixdarija.enchainement import decider

FAUX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outils", "faux_kaggle.py")
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(RACINE, ".github", "workflows", "entrainement-kaggle.yml")
CKPT = "darija-essai-last.ckpt"


def metriques(*sessions, phrases=3, epochs_cible=100):
    """metriques.json comme l'écrit le notebook : sessions = (epochs_faites, val_mel), ..."""
    liste = [{"fin": f"2026-12-1{i}T10:00:00Z", "epochs_faites": e, "val_mel_meilleur": v}
             for i, (e, v) in enumerate(sessions)]
    return {"voix": "darija-essai", "phrases": phrases, "epochs_cible": epochs_cible,
            "fin": liste[-1]["fin"], "sessions": liste}


class BaseFaux(BaseProjet):
    def setUp(self):
        super().setUp()
        self.fichier_etat = os.path.join(self.racine, "faux-kaggle.json")
        self.etat({"compte": "testeur", "dataset": {"version": 3}, "reprise": None,
                   "noyau": "COMPLETE"})
        self._env = {k: os.environ.get(k) for k in ("VOIX_KAGGLE", "FAUX_KAGGLE_ETAT")}
        os.environ["VOIX_KAGGLE"] = f"{sys.executable} {FAUX}"
        os.environ["FAUX_KAGGLE_ETAT"] = self.fichier_etat
        self.projet = self.projet_rempli()
        self.projet.config["entrainement"] = {"epochs": 100}
        self.projet.enregistrer_config()

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        super().tearDown()

    def etat(self, valeurs=None):
        if valeurs is not None:
            with open(self.fichier_etat, "w", encoding="utf-8") as f:
                json.dump(valeurs, f)
        with open(self.fichier_etat, encoding="utf-8") as f:
            return json.load(f)

    def modifier(self, **valeurs):
        self.etat({**self.etat(), **valeurs})

    def appels(self, *debut):
        return [a for a in self.etat().get("appels", []) if a[:len(debut)] == list(debut)]

    def modele_rapatrie(self, nom, contenu_metriques=None, ckpt=True):
        dossier = self.projet.chemin("modeles", nom)
        os.makedirs(dossier)
        if ckpt:
            with open(os.path.join(dossier, CKPT), "wb") as f:
                f.write(b"poids")
        if contenu_metriques is not None:
            with open(os.path.join(dossier, "metriques.json"), "w", encoding="utf-8") as f:
                json.dump(contenu_metriques, f)
        return dossier

    def notebook_envoye(self):
        dossier = self.projet.chemin("kaggle", "notebook")
        with open(os.path.join(dossier, "voix-darija-essai.ipynb"), encoding="utf-8") as f:
            notebook = json.load(f)
        return "".join(notebook["cells"][1]["source"])


class TestReprendre(BaseFaux):
    def test_envoie_le_dernier_checkpoint_et_reprend(self):
        self.modele_rapatrie("20261213-0900", metriques((40, 0.70)))
        recent = self.modele_rapatrie("20261214-0900", metriques((40, 0.70), (80, 0.60)))
        code, sortie, erreur = self.voix("entrainer", "essai", "--reprendre")
        self.assertEqual(code, 0, erreur)
        # Seul le dataset de reprise est envoyé ; le dataset audio n'est pas touché.
        self.assertEqual(self.etat()["dataset"], {"version": 3})
        reprise = self.etat()["reprise"]
        self.assertEqual(reprise["fichiers"], [CKPT, "dataset-metadata.json",
                                               "metriques.json", "session.json"])
        self.assertEqual(reprise["session"], "2026-12-11T10:00:00Z")
        self.assertEqual(self.etat()["push_sources"],
                         [["testeur/voix-darija-essai-donnees", "testeur/voix-darija-essai-reprise"]])
        reglages = self.notebook_envoye()
        self.assertIn("REPRENDRE = True", reglages)
        self.assertIn("PHRASES = 3", reglages)       # lu dans metriques.json
        self.assertIn("EPOCHS = 100", reglages)      # cible totale, pas un reste
        with open(self.projet.chemin("kaggle", "reprise", "metriques.json"), encoding="utf-8") as f:
            self.assertEqual(len(json.load(f)["sessions"]), 2)
        self.assertEqual(os.path.getsize(self.projet.chemin("kaggle", "reprise", CKPT)),
                         os.path.getsize(os.path.join(recent, CKPT)))
        self.assertIn("depuis l'epoch 80", sortie)

    def test_checkpoint_deja_en_ligne_pas_renvoye(self):
        self.modele_rapatrie("20261214-0900", metriques((40, 0.70)))
        self.modifier(reprise={"version": 2, "fichiers": [], "session": "2026-12-10T10:00:00Z"})
        code, sortie, erreur = self.voix("entrainer", "essai", "--reprendre")
        self.assertEqual(code, 0, erreur)
        self.assertEqual(self.appels("datasets", "version"), [])
        self.assertEqual(len(self.appels("kernels", "push")), 1)
        self.assertIn("pas de nouvel envoi", sortie)

    def test_reprise_refusee_si_quota_insuffisant(self):
        self.modele_rapatrie("20261214-0900", metriques((40, 0.70)))
        self.modifier(quota_gpu_h=1.0)
        code, _, erreur = self.voix("entrainer", "essai", "--reprendre")
        self.assertEqual(code, 1)
        self.assertIn("quota GPU Kaggle insuffisant", erreur)
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_sans_checkpoint(self):
        code, _, erreur = self.voix("entrainer", "essai", "--reprendre")
        self.assertEqual(code, 1)
        self.assertIn("--avec-checkpoint", erreur)
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_dataset_audio_absent(self):
        self.modele_rapatrie("20261214-0900", metriques((40, 0.70)))
        self.modifier(dataset=None)
        code, _, erreur = self.voix("entrainer", "essai", "--reprendre")
        self.assertEqual(code, 1)
        self.assertIn("sans --reprendre", erreur)
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_refus_si_run_en_cours(self):
        self.modele_rapatrie("20261214-0900", metriques((40, 0.70)))
        self.modifier(noyau="RUNNING")
        code, _, erreur = self.voix("entrainer", "essai", "--reprendre")
        self.assertEqual(code, 1)
        self.assertIn("déjà", erreur)
        self.assertIsNone(self.etat()["reprise"])

    def test_ancien_modele_sans_metriques(self):
        # Modèle d'un notebook antérieur à la reprise : phrases lues dans lancement.json.
        dossier = self.modele_rapatrie("20261214-0900")
        with open(os.path.join(dossier, "lancement.json"), "w", encoding="utf-8") as f:
            json.dump({"phrases": 3}, f)
        code, _, erreur = self.voix("entrainer", "essai", "--reprendre")
        self.assertEqual(code, 0, erreur)
        self.assertEqual(self.etat()["reprise"]["fichiers"],
                         [CKPT, "dataset-metadata.json", "session.json"])

    def test_preparer_sans_envoyer(self):
        self.modele_rapatrie("20261214-0900", metriques((40, 0.70)))
        code, _, erreur = self.voix("entrainer", "essai", "--reprendre", "--preparer")
        self.assertEqual(code, 0, erreur)
        self.assertEqual(self.appels("datasets"), [])
        self.assertEqual(self.appels("kernels", "push"), [])
        self.assertTrue(os.path.exists(self.projet.chemin("kaggle", "reprise", CKPT)))


class TestEnchainer(BaseFaux):
    def sortie_kaggle(self, contenu_metriques, ckpt=True):
        sorties = ["darija-essai.onnx", "darija-essai.onnx.json", "train.log", "metriques.json"]
        self.modifier(sorties=sorties + ([CKPT] if ckpt else []),
                      contenus={"metriques.json": json.dumps(contenu_metriques)})

    def test_run_en_cours_rien_a_faire(self):
        self.modifier(noyau="RUNNING", journal=["[suivi 3h00] epoch 50/100"])
        code, sortie, _ = self.voix("enchainer", "essai")
        self.assertEqual(code, 0)
        self.assertIn("epoch 50/100", sortie)
        self.assertEqual(self.appels("kernels", "output"), [])
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_session_finie_relance(self):
        self.sortie_kaggle(metriques((40, 0.70)))
        code, sortie, erreur = self.voix("enchainer", "essai")
        self.assertEqual(code, 0, erreur)
        self.assertEqual(self.etat()["reprise"]["session"], "2026-12-10T10:00:00Z")
        self.assertIn(CKPT, self.etat()["reprise"]["fichiers"])
        self.assertEqual(len(self.appels("kernels", "push")), 1)
        self.assertEqual(self.etat()["noyau"], "QUEUED")
        self.assertIn("REPRENDRE = True", self.notebook_envoye())
        # Rien du modèle ONNX n'est téléchargé, le checkpoint seulement pour l'envoi.
        (dossier,) = os.listdir(self.projet.chemin("modeles"))
        self.assertEqual(sorted(os.listdir(self.projet.chemin("modeles", dossier))),
                         [CKPT, "darija-essai.onnx.json", "metriques.json", "train.log"])
        # Passage suivant : le run est en file d'attente, rien ne repart.
        self.assertEqual(self.voix("enchainer", "essai")[0], 0)
        self.assertEqual(len(self.appels("kernels", "push")), 1)

    def test_session_ramenee_au_quota_restant(self):
        # Une session coupée par le quota hebdomadaire ne rend rien : elle doit
        # finir avant (quota restant - marge, au quart d'heure inférieur).
        self.sortie_kaggle(metriques((40, 0.70)))
        self.modifier(quota_gpu_h=6.9)
        code, sortie, erreur = self.voix("enchainer", "essai")
        self.assertEqual(code, 0, erreur)
        self.assertIn("DUREE_MAX_H = 6.25", self.notebook_envoye())
        self.assertIn("ramenée à 6.25 h", sortie)

    def test_quota_epuise_attend_sans_rien_envoyer(self):
        self.sortie_kaggle(metriques((40, 0.70)))
        self.modifier(quota_gpu_h=2.2)
        code, sortie, erreur = self.voix("enchainer", "essai")
        self.assertEqual(code, 0, erreur)
        self.assertIn("quota GPU Kaggle insuffisant", sortie)
        self.assertIn("2026-12-19", sortie)
        self.assertEqual(self.appels("kernels", "push"), [])
        self.assertIsNone(self.etat()["reprise"])
        self.assertFalse(any(re.search("ckpt", a[-2]) for a in self.appels("kernels", "output")))
        # Quota renouvelé : le passage suivant relance.
        self.modifier(quota_gpu_h=30.0)
        self.assertEqual(self.voix("enchainer", "essai")[0], 0)
        self.assertEqual(len(self.appels("kernels", "push")), 1)
        self.assertIn("DUREE_MAX_H = 11.0", self.notebook_envoye())

    def test_checkpoint_deja_envoye_pas_retelecharge(self):
        # Envoi réussi, mais lancement du notebook raté au passage précédent.
        self.sortie_kaggle(metriques((40, 0.70)))
        self.modifier(reprise={"version": 1, "fichiers": [], "session": "2026-12-10T10:00:00Z"})
        code, _, erreur = self.voix("enchainer", "essai")
        self.assertEqual(code, 0, erreur)
        self.assertFalse(any(re.search("ckpt", a[-2]) for a in self.appels("kernels", "output")))
        self.assertEqual(self.appels("datasets", "version"), [])
        self.assertEqual(len(self.appels("kernels", "push")), 1)

    def test_cible_atteinte(self):
        self.sortie_kaggle(metriques((60, 0.70), (100, 0.60)))
        code, sortie, _ = self.voix("enchainer", "essai")
        self.assertEqual(code, 2)
        self.assertIn("cible 100 atteinte", sortie)
        self.assertEqual(self.appels("kernels", "push"), [])
        self.assertIsNone(self.etat()["reprise"])

    def test_val_mel_stable(self):
        self.sortie_kaggle(metriques((20, 0.700), (40, 0.600), (60, 0.598), (80, 0.597)))
        code, sortie, _ = self.voix("enchainer", "essai")
        self.assertEqual(code, 2)
        self.assertIn("ne progresse plus", sortie)
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_run_en_echec(self):
        self.modifier(noyau="ERROR", echec="CUDA out of memory", sorties=["train.log"])
        code, sortie, _ = self.voix("enchainer", "essai")
        self.assertEqual(code, 3)
        self.assertIn("CUDA out of memory", sortie)
        (dossier,) = os.listdir(self.projet.chemin("modeles"))
        self.assertTrue(dossier.endswith("-echec"))
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_aucune_epoch_gagnee(self):
        self.sortie_kaggle(metriques((40, 0.70), (40, 0.69)))
        code, sortie, _ = self.voix("enchainer", "essai")
        self.assertEqual(code, 3)
        self.assertIn("aucune epoch", sortie)
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_sortie_sans_checkpoint(self):
        self.sortie_kaggle(metriques((40, 0.70)), ckpt=False)
        code, _, erreur = self.voix("enchainer", "essai")
        self.assertEqual(code, 1)
        self.assertIn("garder_checkpoint", erreur)
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_sortie_sans_metriques(self):
        self.modifier(sorties=["darija-essai.onnx", "train.log", CKPT])
        code, _, erreur = self.voix("enchainer", "essai")
        self.assertEqual(code, 1)
        self.assertIn("metriques.json", erreur)

    def test_jamais_lance(self):
        self.modifier(noyau=None)
        code, _, erreur = self.voix("enchainer", "essai")
        self.assertEqual(code, 1)
        self.assertIn("première session", erreur)

    def test_connexion_expiree(self):
        self.modifier(expire=True)
        code, _, erreur = self.voix("enchainer", "essai")
        self.assertEqual(code, 1)
        self.assertIn("auth login", erreur)


class TestDecision(unittest.TestCase):
    def test_continuer(self):
        d = decider(metriques((40, 0.70), (80, 0.60)), 100, 0.01, 2)
        self.assertEqual(d.suite, enchainement.CONTINUER)

    def test_cible(self):
        self.assertEqual(decider(metriques((100, 0.6)), 100, 0.01, 2).suite, enchainement.CIBLE)

    def test_une_session_sans_progres_ne_suffit_pas(self):
        d = decider(metriques((20, 0.70), (40, 0.60), (60, 0.599)), 100, 0.01, 2)
        self.assertEqual(d.suite, enchainement.CONTINUER)

    def test_plateau_apres_patience(self):
        d = decider(metriques((20, 0.70), (40, 0.60), (60, 0.599), (80, 0.598)), 100, 0.01, 2)
        self.assertEqual(d.suite, enchainement.PLATEAU)

    def test_progres_qui_repart(self):
        d = decider(metriques((20, 0.70), (40, 0.699), (60, 0.698), (80, 0.60)), 100, 0.01, 2)
        self.assertEqual(d.suite, enchainement.CONTINUER)

    def test_val_mel_inconnu(self):
        d = decider(metriques((20, None), (40, None)), 100, 0.01, 2)
        self.assertEqual(d.suite, enchainement.CONTINUER)

    def test_patience_zero_desactive_le_plateau(self):
        d = decider(metriques((20, 0.6), (40, 0.6), (60, 0.6)), 100, 0.01, 0)
        self.assertEqual(d.suite, enchainement.CONTINUER)

    def test_aucune_session(self):
        self.assertEqual(decider({"sessions": []}, 100, 0.01, 2).suite, enchainement.BLOQUE)


class TestNotebookReprise(unittest.TestCase):
    def test_reprise_passe_ckpt_path_et_retire_le_chronometre(self):
        from voixdarija.architectures import piper
        from voixdarija.projet import ENTRAINEMENT
        nb = piper.notebook_kaggle("darija-x", 42, 22050, ENTRAINEMENT, reprendre=True)
        self.assertIn("REPRENDRE = True", "".join(nb["cells"][1]["source"]))
        for cellule in nb["cells"]:
            if cellule["cell_type"] == "code":
                compile("".join(cellule["source"]), "cellule", "exec")
        tout = "".join("".join(c["source"]) for c in nb["cells"])
        for attendu in ('"--ckpt_path"', 'startswith("Timer")', "*-last.ckpt", "metriques.json",
                        '"epochs_faites"', '"val_mel_meilleur"'):
            self.assertIn(attendu, tout)
        self.assertIn("REPRENDRE = False",
                      "".join(piper.notebook_kaggle("darija-x", 42, 22050, ENTRAINEMENT)["cells"][1]["source"]))

    def test_metriques_gardees_dans_la_sortie(self):
        from voixdarija.architectures import piper
        from voixdarija.projet import ENTRAINEMENT
        nb = piper.notebook_kaggle("darija-x", 42, 22050, ENTRAINEMENT)
        export = next("".join(c["source"]) for c in nb["cells"] if "GARDER" in "".join(c["source"]))
        (ligne,) = [l for l in export.splitlines() if l.startswith("GARDER = {")]
        self.assertIn('"metriques.json"', ligne)

    def test_installation_hors_du_journal_et_bornee(self):
        """Le flux en direct de Kaggle s'arrête à 600 lignes : la sortie de
        l'installation va dans un fichier, et une commande bloquée échoue."""
        import contextlib, io, subprocess, sys, tempfile, time
        from voixdarija.architectures import piper
        from voixdarija.projet import ENTRAINEMENT
        nb = piper.notebook_kaggle("darija-x", 42, 22050, ENTRAINEMENT)
        installation = next("".join(c["source"]) for c in nb["cells"]
                            if "Installer Piper" in "".join(c["source"]))
        definitions = installation.split('PIPER = "')[0]
        with tempfile.TemporaryDirectory() as d:
            espace = {"os": os, "subprocess": subprocess, "sys": sys, "time": time}
            exec(definitions, espace)
            espace["INSTALL_LOG"] = os.path.join(d, "installation.log")
            bavard = [sys.executable, "-c", "for i in range(3000): print('warning', i)"]
            affiche = io.StringIO()
            with contextlib.redirect_stdout(affiche):
                espace["run"](bavard)
            self.assertLess(len(affiche.getvalue().splitlines()), 5)
            with open(espace["INSTALL_LOG"], encoding="utf-8") as f:
                self.assertIn("warning 2999", f.read())
            with contextlib.redirect_stdout(io.StringIO()) as sortie:
                with self.assertRaisesRegex(RuntimeError, "bloquée"):
                    espace["run"]([sys.executable, "-c", "import time; time.sleep(5)"], timeout=1)
                with self.assertRaisesRegex(RuntimeError, "code 3"):
                    espace["run"]([sys.executable, "-c", "print('erreur finale'); raise SystemExit(3)"])
            self.assertIn("erreur finale", sortie.getvalue())

    def test_motif_val_mel_des_checkpoints(self):
        from voixdarija.architectures import piper
        from voixdarija.projet import ENTRAINEMENT
        nb = piper.notebook_kaggle("darija-x", 42, 22050, ENTRAINEMENT)
        export = next("".join(c["source"]) for c in nb["cells"] if "GARDER" in "".join(c["source"]))
        motif = re.search(r're\.search\(metrique \+ r"([^"]+)"', export).group(1)
        m = re.search("val_mel" + motif, "epoch=129-val_mel=0.5012.ckpt")
        self.assertEqual(m.group(1), "0.5012")


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        with open(WORKFLOW, encoding="utf-8") as f:
            self.texte = f.read()

    def test_planifie_et_manuel(self):
        self.assertRegex(self.texte, r'cron: "17,47 \* \* \* \*"')
        self.assertIn("workflow_dispatch:", self.texte)
        self.assertIn("concurrency:", self.texte)

    def test_cle_kaggle_seulement_par_secret(self):
        self.assertIn("KAGGLE_API_TOKEN: ${{ secrets.KAGGLE_API_TOKEN }}", self.texte)
        self.assertNotRegex(self.texte, r"KAGGLE_(KEY|API_TOKEN):\s*['\"]?[A-Za-z0-9_]{8,}")
        self.assertNotIn("kaggle.json", self.texte)

    def test_lance_enchainer_et_s_arrete(self):
        self.assertIn("-m voixdarija enchainer", self.texte)
        self.assertIn("gh workflow disable", self.texte)
        for code in ("2)", "3)"):
            self.assertIn(code, self.texte)

    def test_ne_publie_ni_audio_ni_modele(self):
        self.assertNotIn("git push", self.texte)
        self.assertNotIn("git commit", self.texte)
        chemins = re.findall(r"^\s+voix/\S+", self.texte, re.M)
        self.assertTrue(chemins)
        for chemin in chemins:
            self.assertRegex(chemin.strip(), r"\.(json|log)$")


class TestGitignore(unittest.TestCase):
    def test_audio_et_modeles_hors_git(self):
        with open(os.path.join(RACINE, ".gitignore"), encoding="utf-8") as f:
            lignes = set(f.read().splitlines())
        for motif in ("*.wav", "*.ckpt", "voix/*/modeles/", "voix/*/kaggle/", "voix/*/dataset/"):
            self.assertIn(motif, lignes)


if __name__ == "__main__":
    unittest.main()
