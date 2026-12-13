"""Projets de voix (voix.json, script, sessions), commande `voix` et page d'écoute.

Tout se passe dans un dossier temporaire désigné par VOIX_RACINE.
"""
import contextlib
import io
import json
import math
import os
import shutil
import struct
import tempfile
import unittest
import wave

from voixdarija.cli import main
from voixdarija.clips import lire_decoupage
from voixdarija.ecoute import page_ecoute
from voixdarija.projet import ErreurProjet, Projet
from voixdarija.script import PhraseScript

SR = 24000


def ecrire_session(chemin, n_phrases, sr=SR):
    """WAV synthétique : n rafales de 0,8 s (sinus 220 Hz) séparées de 0,6 s de silence."""
    trames = []
    for _ in range(n_phrases):
        trames += [0] * int(0.6 * sr)
        trames += [int(8000 * math.sin(2 * math.pi * 220 * i / sr)) for i in range(int(0.8 * sr))]
    trames += [0] * int(0.6 * sr)
    with wave.open(chemin, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack(f"<{len(trames)}h", *trames))


class BaseProjet(unittest.TestCase):
    def setUp(self):
        self.racine = tempfile.mkdtemp(prefix="voixdarija-projets-")
        self._ancienne = os.environ.get("VOIX_RACINE")
        os.environ["VOIX_RACINE"] = self.racine

    def tearDown(self):
        if self._ancienne is None:
            os.environ.pop("VOIX_RACINE", None)
        else:
            os.environ["VOIX_RACINE"] = self._ancienne
        shutil.rmtree(self.racine)

    def projet_rempli(self, nom="essai", phrases=("salem", "chnoua 7walek", "yaatik essa7a")):
        projet = Projet.creer(nom, "Test")
        with open(projet.chemin("script.tsv"), "a", encoding="utf-8") as f:
            for i, texte in enumerate(phrases, start=1):
                f.write(f"t_{i:03d}\t\t{texte}\n")
        return projet

    def declarer(self, projet, sessions):
        projet.config["sessions"] = sessions
        projet.enregistrer_config()

    def voix(self, *args):
        sortie, erreur = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(sortie), contextlib.redirect_stderr(erreur):
            code = main(list(args))
        return code, sortie.getvalue(), erreur.getvalue()


class TestProjet(BaseProjet):
    def test_creer_puis_charger(self):
        Projet.creer("ali", "Ali")
        projet = Projet.charger("ali")
        self.assertEqual(projet.config["locuteur"], "Ali")
        self.assertEqual(projet.config["dialecte"], "tunisien")
        self.assertTrue(os.path.isdir(projet.chemin("enregistrements")))
        self.assertEqual(projet.dossier_dataset, os.path.join(self.racine, "ali", "dataset", "piper"))

    def test_creer_refuse(self):
        Projet.creer("ali", "Ali")
        for args in (("ali", "Ali"), ("a b", "X"), ("", "X")):
            with self.subTest(args=args), self.assertRaises(ErreurProjet):
                Projet.creer(*args)
        with self.assertRaises(ErreurProjet):
            Projet.creer("autre", "X", dialecte="marocain")
        with self.assertRaises(ErreurProjet):
            Projet.creer("autre2", "X", architecture="inconnue")

    def test_charger_absent(self):
        with self.assertRaises(ErreurProjet):
            Projet.charger("personne")

    def test_reglage_inconnu(self):
        projet = Projet.creer("ali", "Ali")
        projet.config["decoupage"] = {"seuil_magique": 3}
        projet.enregistrer_config()
        with self.assertRaises(ErreurProjet):
            Projet.charger("ali")

    def test_reglages_personnalises(self):
        projet = Projet.creer("ali", "Ali")
        projet.config["decoupage"] = {"marge_s": 0.3}
        projet.enregistrer_config()
        self.assertEqual(Projet.charger("ali").reglages_decoupage.marge_s, 0.3)

    def test_phrases_calculees(self):
        phrases = self.projet_rempli().phrases()
        self.assertEqual([p.id for p in phrases], ["t_001", "t_002", "t_003"])
        self.assertEqual(phrases[1].phonemes, "ʃ n u a | ħ w a l e k")

    def test_script_invalide(self):
        for ligne in ("t_001\t\tbis\n", "\t\tsans id\n", "t_009\t\txyz\n"):
            with self.subTest(ligne=ligne):
                projet = self.projet_rempli(nom="p" + str(abs(hash(ligne)) % 10000))
                with open(projet.chemin("script.tsv"), "a", encoding="utf-8") as f:
                    f.write(ligne)
                with self.assertRaises(ErreurProjet):
                    projet.phrases()

    def test_colonne_phonemes_perimee(self):
        projet = Projet.creer("ali", "Ali")
        with open(projet.chemin("script.tsv"), "w", encoding="utf-8") as f:
            f.write("id\ttexte_arabe\tarabizi\tphonemes\nt_001\t\tsalem\ts a l e m\n")
        self.assertEqual(projet.phrases()[0].phonemes, "s a l e m")
        with open(projet.chemin("script.tsv"), "w", encoding="utf-8") as f:
            f.write("id\ttexte_arabe\tarabizi\tphonemes\nt_001\t\tsalem\ts a l a m\n")
        with self.assertRaises(ErreurProjet):
            projet.phrases()

    def test_sessions(self):
        projet = self.projet_rempli()
        phrases = projet.phrases()
        self.declarer(projet, [{"fichier": "enregistrements/a.wav", "phrases": ["t_001", "t_002"]},
                               {"fichier": "enregistrements/b.wav", "phrases": ["t_003", "t_003"]}])
        sessions = projet.sessions(phrases)
        self.assertEqual([(s.debut, s.fin) for s in sessions], [(0, 2), (2, 3)])
        for mauvaises in ([],
                          [{"fichier": "a", "phrases": ["t_001", "t_002"]}],            # trou final
                          [{"fichier": "a", "phrases": ["t_002", "t_003"]}],            # trou initial
                          [{"fichier": "a", "phrases": ["t_001", "t_002"]},
                           {"fichier": "b", "phrases": ["t_002", "t_003"]}],            # chevauchement
                          [{"fichier": "a", "phrases": ["t_001", "t_404"]}],            # id inconnu
                          [{"fichier": "a"}]):                                          # mal décrite
            with self.subTest(sessions=mauvaises), self.assertRaises(ErreurProjet):
                self.declarer(projet, mauvaises)
                projet.sessions(phrases)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg absent")
class TestCommande(BaseProjet):
    def preparer(self):
        projet = self.projet_rempli()
        ecrire_session(projet.chemin("enregistrements", "s1.wav"), 2)
        ecrire_session(projet.chemin("enregistrements", "s2.wav"), 1)
        self.declarer(projet, [{"fichier": "enregistrements/s1.wav", "phrases": ["t_001", "t_002"]},
                               {"fichier": "enregistrements/s2.wav", "phrases": ["t_003", "t_003"]}])
        return projet

    def test_parcours_complet(self):
        projet = self.preparer()
        code, sortie, _ = self.voix("verifier", "essai")
        self.assertEqual(code, 0, sortie)
        self.assertIn("Prêt pour", sortie)

        code, sortie, _ = self.voix("decouper", "essai")
        self.assertEqual(code, 0, sortie)
        decoupage = lire_decoupage(projet.dossier_clips)
        self.assertEqual([p["id"] for p in decoupage["phrases"]], ["t_001", "t_002", "t_003"])
        for p in decoupage["phrases"]:
            self.assertAlmostEqual(p["parole_s"], 0.8, delta=0.05)
            with wave.open(os.path.join(projet.dossier_clips, "wav", p["id"] + ".wav")) as w:
                self.assertEqual((w.getnchannels(), w.getframerate()), (1, 22050))

        code, sortie, _ = self.voix("ecouter", "essai", "--sans-ouvrir")
        self.assertEqual(code, 0)
        with open(projet.chemin("ecoute.html"), encoding="utf-8") as f:
            self.assertIn('src="clips/wav/t_002.wav"', f.read())

        code, sortie, _ = self.voix("dataset", "essai")
        self.assertEqual(code, 0, sortie)
        with open(os.path.join(projet.dossier_dataset, "metadata.csv"), encoding="utf-8") as f:
            lignes = f.read().splitlines()
        self.assertEqual(len(lignes), 3)
        self.assertTrue(lignes[0].startswith("t_001.wav|salem|1 0 "))
        with open(os.path.join(projet.dossier_dataset, "phoneme_id_map.json"), encoding="utf-8") as f:
            carte = json.load(f)
        self.assertEqual((carte["_"], carte["^"], carte["$"]), (0, 1, 2))

    def test_verifier_trop_peu_de_blocs(self):
        projet = self.preparer()
        ecrire_session(projet.chemin("enregistrements", "s1.wav"), 1)
        code, sortie, _ = self.voix("verifier", "essai")
        self.assertEqual(code, 1)
        self.assertIn("❌", sortie)

    def test_dataset_sans_clips(self):
        self.preparer()
        code, _, erreur = self.voix("dataset", "essai")
        self.assertEqual(code, 1)
        self.assertIn("voix decouper essai", erreur)

    def test_clips_perimes(self):
        projet = self.preparer()
        self.assertEqual(self.voix("decouper", "essai")[0], 0)
        with open(projet.chemin("script.tsv"), "a", encoding="utf-8") as f:
            f.write("t_004\t\tbislema\n")
        self.declarer(projet, [{"fichier": "enregistrements/s1.wav", "phrases": ["t_001", "t_002"]},
                               {"fichier": "enregistrements/s2.wav", "phrases": ["t_003", "t_004"]}])
        code, _, erreur = self.voix("dataset", "essai")
        self.assertEqual(code, 1)
        self.assertIn("ne correspondent plus", erreur)

    def test_nouveau_et_projet_absent(self):
        code, sortie, _ = self.voix("nouveau", "neuf", "--locuteur", "Neuf")
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(self.racine, "neuf", "voix.json")))
        code, _, erreur = self.voix("verifier", "fantome")
        self.assertEqual(code, 1)
        self.assertIn("introuvable", erreur)


class TestPageEcoute(BaseProjet):
    def test_suspects_en_tete_et_echappement(self):
        projet = self.projet_rempli()
        phrases = [PhraseScript("t_001", "salem", "s a l e m"),
                   PhraseScript("t_002", "<b>chnoua</b>", "", "شنوة")]
        decoupage = {"phrases": [
            {"id": "t_001", "ratio": 1.0, "parole_s": 1.0, "marge_avant_s": 0.25,
             "marge_apres_s": 0.25, "alertes": []},
            {"id": "t_002", "ratio": 1.6, "parole_s": 1.2, "marge_avant_s": 0.25,
             "marge_apres_s": 0.05, "alertes": ["débit", "fin serrée"]}]}
        page = page_ecoute("essai", phrases, decoupage, projet.dossier, projet.dossier_clips)
        self.assertLess(page.index("t_002"), page.index("t_001"))
        self.assertNotIn("<b>chnoua</b>", page)
        self.assertIn("&lt;b&gt;chnoua&lt;/b&gt;", page)


if __name__ == "__main__":
    unittest.main()
