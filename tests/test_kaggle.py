"""Commandes entrainer / suivre / recuperer contre un faux CLI Kaggle."""
import json
import os
import shutil
import sys
import unittest

from tests.test_projet_cli import BaseProjet, ecrire_session

FAUX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outils", "faux_kaggle.py")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg absent")
class TestKaggle(BaseProjet):
    def setUp(self):
        super().setUp()
        self.fichier_etat = os.path.join(self.racine, "faux-kaggle.json")
        self.etat({"compte": "testeur", "dataset": None, "noyau": None})
        self._env = {k: os.environ.get(k) for k in ("VOIX_KAGGLE", "FAUX_KAGGLE_ETAT")}
        os.environ["VOIX_KAGGLE"] = f"{sys.executable} {FAUX}"
        os.environ["FAUX_KAGGLE_ETAT"] = self.fichier_etat
        projet = self.projet_rempli()
        ecrire_session(projet.chemin("enregistrements", "s1.wav"), 3)
        self.declarer(projet, [{"fichier": "enregistrements/s1.wav", "phrases": ["t_001", "t_003"]}])
        self.assertEqual(self.voix("decouper", "essai")[0], 0)
        self.projet = projet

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

    def test_premier_lancement(self):
        code, sortie, erreur = self.voix("entrainer", "essai", "--epochs", "50")
        self.assertEqual(code, 0, erreur)
        self.assertEqual(len(self.appels("datasets", "create")), 1)
        push = self.appels("kernels", "push")
        self.assertEqual(len(push), 1)
        self.assertIn("NvidiaTeslaT4", push[0])
        dossier = self.projet.chemin("kaggle")
        with open(os.path.join(dossier, "notebook", "kernel-metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["id"], "testeur/voix-darija-essai")
        self.assertEqual(meta["dataset_sources"], ["testeur/voix-darija-essai-donnees"])
        self.assertTrue(meta["is_private"] and meta["enable_gpu"] and meta["enable_internet"])
        with open(os.path.join(dossier, "notebook", "voix-darija-essai.ipynb"), encoding="utf-8") as f:
            notebook = json.load(f)
        code_source = "".join(notebook["cells"][1]["source"])
        self.assertIn("EPOCHS = 50", code_source)
        self.assertIn("PHRASES = 3", code_source)
        self.assertEqual(sorted(os.listdir(os.path.join(dossier, "donnees"))),
                         ["dataset-metadata.json", "metadata.csv", "phoneme_id_map.json", "wav"])
        self.assertEqual(sorted(os.listdir(os.path.join(dossier, "donnees", "wav"))),
                         ["t_001.wav", "t_002.wav", "t_003.wav"])
        # Les WAV partent en une seule archive (-r zip), pas un par un.
        (create,) = self.appels("datasets", "create")
        self.assertEqual(create[create.index("-r") + 1], "zip")
        with open(os.path.join(dossier, "lancement.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["version_dataset"], 1)

    def test_relance_versionne_le_dataset(self):
        self.modifier(dataset={"version": 4}, noyau="COMPLETE")
        code, _, erreur = self.voix("entrainer", "essai")
        self.assertEqual(code, 0, erreur)
        self.assertEqual(len(self.appels("datasets", "create")), 0)
        self.assertEqual(len(self.appels("datasets", "version")), 1)
        self.assertEqual(self.etat()["dataset"]["version"], 5)

    def test_refus_si_run_en_cours(self):
        for statut in ("RUNNING", "QUEUED"):
            with self.subTest(statut=statut):
                self.modifier(noyau=statut)
                code, _, erreur = self.voix("entrainer", "essai")
                self.assertEqual(code, 1)
                self.assertIn("déjà", erreur)
        self.assertEqual(self.appels("kernels", "push"), [])
        self.assertEqual(self.appels("datasets", "create"), [])

    def test_non_connecte(self):
        self.modifier(connecte=False)
        code, _, erreur = self.voix("entrainer", "essai")
        self.assertEqual(code, 1)
        self.assertIn("auth login", erreur)

    def test_compte_de_voix_json_prioritaire(self):
        self.projet.config["kaggle"] = {"compte": "autre"}
        self.projet.enregistrer_config()
        self.assertEqual(self.voix("entrainer", "essai")[0], 0)
        self.assertEqual(self.appels("config", "view"), [])
        self.assertEqual(self.appels("kernels", "push")[0][:2], ["kernels", "push"])
        with open(self.projet.chemin("kaggle", "notebook", "kernel-metadata.json")) as f:
            self.assertEqual(json.load(f)["id"], "autre/voix-darija-essai")

    def test_connexion_expiree_pas_prise_pour_absence(self):
        # Constaté le 2026-12-14 : jeton OAuth expiré → « permission refusée »
        # sur le notebook, que l'outil prenait pour « jamais lancé ».
        self.modifier(noyau="RUNNING", dataset={"version": 1}, expire=True)
        for commande in (("suivre", "essai"), ("entrainer", "essai"), ("recuperer", "essai")):
            with self.subTest(commande=commande):
                code, sortie, erreur = self.voix(*commande)
                self.assertEqual(code, 1)
                self.assertIn("auth login --force", erreur)
                self.assertNotIn("jamais lancé", sortie)
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_refus_de_creation_du_dataset(self):
        # Constaté le 2026-12-14 : « Dataset creation error » sort avec le code 0 ;
        # l'outil attendait alors 30 min un dataset inexistant.
        self.modifier(creation_erreur="Too many files")
        code, _, erreur = self.voix("entrainer", "essai")
        self.assertEqual(code, 1)
        self.assertIn("Too many files", erreur)
        self.assertEqual(self.appels("datasets", "status")[1:], [])   # pas d'attente
        self.assertEqual(self.appels("kernels", "push"), [])

    def test_erreur_de_push(self):
        self.modifier(push_erreur="Notebook not valid")
        code, _, erreur = self.voix("entrainer", "essai")
        self.assertEqual(code, 1)
        self.assertIn("Notebook not valid", erreur)

    def test_suivre(self):
        self.modifier(noyau="RUNNING", journal=[
            "installation", "[suivi 0h05] epoch 0/1000", "bruit", "[suivi 0h10] epoch 10/1000",
            "[suivi 0h15] epoch 20/1000", "[suivi 0h20] epoch 30/1000"])
        code, sortie, _ = self.voix("suivre", "essai")
        self.assertEqual(code, 0)
        self.assertIn("en cours", sortie)
        self.assertIn("epoch 30/1000", sortie)
        self.assertNotIn("epoch 0/1000", sortie)    # les 3 derniers bilans seulement

    def test_recuperer_reussi(self):
        self.voix("entrainer", "essai")
        self.modifier(noyau="COMPLETE", sorties=[
            "darija-essai.onnx", "darija-essai.onnx.json", "train.log",
            "darija-essai-last.ckpt", "voix-darija-essai.log"])
        code, sortie, erreur = self.voix("recuperer", "essai")
        self.assertEqual(code, 0, erreur)
        modeles = os.listdir(self.projet.chemin("modeles"))
        self.assertEqual(len(modeles), 1)
        self.assertFalse(modeles[0].endswith("-echec"))
        dossier = self.projet.chemin("modeles", modeles[0])
        self.assertEqual(sorted(os.listdir(dossier)),
                         ["darija-essai.onnx", "darija-essai.onnx.json", "lancement.json",
                          "train.log", "voix-darija-essai.log"])
        code, _, _ = self.voix("recuperer", "essai", "--avec-checkpoint")
        self.assertIn("darija-essai-last.ckpt", os.listdir(dossier))

    def test_recuperer_echec_journaux_seulement(self):
        self.modifier(noyau="ERROR", echec="CUDA out of memory",
                      sorties=["train.log", "voix-darija-essai.log", "events.out.tfevents"])
        code, sortie, _ = self.voix("recuperer", "essai")
        self.assertEqual(code, 0)
        self.assertIn("CUDA out of memory", sortie)
        (dossier,) = os.listdir(self.projet.chemin("modeles"))
        self.assertTrue(dossier.endswith("-echec"))
        self.assertEqual(sorted(os.listdir(self.projet.chemin("modeles", dossier))),
                         ["train.log", "voix-darija-essai.log"])

    def test_recuperer_refuse_pendant_le_run(self):
        self.modifier(noyau="RUNNING")
        code, _, erreur = self.voix("recuperer", "essai")
        self.assertEqual(code, 1)
        self.assertIn("en cours", erreur)


if __name__ == "__main__":
    unittest.main()


class TestNotebookPiper(unittest.TestCase):
    def test_reglages_remplis_et_code_valide(self):
        from voixdarija.architectures import piper
        from voixdarija.projet import ENTRAINEMENT
        nb = piper.notebook_kaggle("darija-x", 42, 22050, {**ENTRAINEMENT, "garder_checkpoint": False})
        reglages = "".join(nb["cells"][1]["source"])
        for attendu in ("VOICE_NAME = 'darija-x'", "PHRASES = 42", "KEEP_CHECKPOINT = False",
                        "VALIDATION_EVERY = 10", "EPOCHS = 1000"):
            self.assertIn(attendu, reglages)
        espace = {}
        exec(reglages, espace)
        self.assertEqual(espace["BATCH_SIZE"], 16)
        for cellule in nb["cells"]:
            if cellule["cell_type"] == "code":
                compile("".join(cellule["source"]), "cellule", "exec")
        tout = "".join("".join(c["source"]) for c in nb["cells"])
        for option in ('"--trainer.devices","1"', "--data.dataset_type", "phoneme_ids",
                       "check_val_every_n_epoch"):
            self.assertIn(option, tout)

    def test_reglage_manquant(self):
        from voixdarija.architectures import piper
        with self.assertRaises(KeyError):
            piper.notebook_kaggle("darija-x", 1, 22050, {"epochs": 1})
