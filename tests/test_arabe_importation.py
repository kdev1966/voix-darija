"""Écriture arabe vocalisée (convertisseur, projets) et import d'un corpus découpé."""
import json
import math
import os
import shutil
import struct
import tempfile
import unittest
import wave

from tests.test_projet_cli import BaseProjet
from voixdarija.phonemes import convertisseur, ecriture_du_texte
from voixdarija.phonemes.tunisien_arabe import phonemize, phonemize_word
from voixdarija.projet import Projet
from voixdarija.synthese import ids_texte


class TestConvertisseurArabe(unittest.TestCase):
    CAS = {
        "الصُّوتْ": "e sˤ: u: t",          # article + solaire : l muet, gémination
        "الْمَرَضْ": "e l m a r a dˤ",      # article + lunaire
        "بِالسِّيفْ": "b i s: i: f",        # ا de liaison et l muets après bi-
        "نَبْرِةْ": "n a b r i t",          # ة avec soukoun : t (état construit)
        "حَاجَة": "ħ a: ʒ a",              # ة finale après fatha : pas de a doublé
        "قْوِيَّة": "q w i j: a",           # ة finale, ي géminé
        "مْتَاعُو": "m t a: ʕ u",           # voyelle longue finale abrégée
        "الْيُومْ": "e l j u: m",           # و nu après damma : u long
        "مَوْضُوعْ": "m a w dˤ u: ʕ",       # وْ après fatha : diphtongue
        "وَلِيْ": "w a l i",                # يْ après kasra : i long (abrégé en finale)
        "عْلَى": "ʕ l a",                  # ى final
        "آخِرْ": "ʔ a: x i r",              # آ
        "إِلِّي": "ʔ i l: i",               # إ + chadda
        "اَثِينَا": "a θ i: n a",           # ا initial vocalisé
        "احْلِيلِي": "e ħ l i: l i",        # ا initial nu : voyelle d'appui
        "الْلَّهْ": "e l: a h",
    }

    def test_mots(self):
        for mot, attendu in self.CAS.items():
            with self.subTest(mot=mot):
                self.assertEqual(" ".join(phonemize_word(mot)), attendu)

    def test_phrase_et_prosodie(self):
        self.assertEqual(phonemize("شْنُوَّة أَحْوَالِكْ؟"),
                         ["ʃ", "n", "u", "w:", "a", "|", "ʔ", "a", "ħ", "w", "a:", "l", "i", "k", "?"])

    def test_signe_orphelin_ignore(self):
        self.assertEqual(phonemize_word("ِلكْتِيبَة"), ["l", "k", "t", "i:", "b", "a"])

    def test_caractere_inconnu(self):
        with self.assertRaises(ValueError):
            phonemize("سَلَامْ abc")

    def test_registre_et_detection(self):
        self.assertIs(convertisseur("tunisien", "arabe"), phonemize)
        self.assertEqual(ecriture_du_texte("عَسْلَامَة"), "arabe")
        self.assertEqual(ecriture_du_texte("aslema"), "arabizi")
        with self.assertRaises(ValueError):
            convertisseur("tunisien", "cyrillique")

    def test_synthese_detecte_l_ecriture(self):
        carte = {s: i for i, s in enumerate(["_", "^", "$", " ", "s", "a", "l", "a:", "m", "e"])}
        self.assertEqual(ids_texte("سَلَامْ", "tunisien", carte)[0], ["s", "a", "l", "a:", "m"])
        self.assertEqual(ids_texte("salem", "tunisien", carte)[0], ["s", "a", "l", "e", "m"])


class TestProjetArabe(BaseProjet):
    def test_phrases_depuis_texte_arabe(self):
        projet = Projet.creer("ar", "X")
        projet.config["ecriture"] = "arabe"
        projet.enregistrer_config()
        with open(projet.chemin("script.tsv"), "w", encoding="utf-8") as f:
            f.write("id\ttexte_arabe\nt_1\tسَلَامْ\n")
        (phrase,) = Projet.charger("ar").phrases()
        self.assertEqual((phrase.phonemes, phrase.texte, phrase.arabizi), ("s a l a: m", "سَلَامْ", ""))

    def test_ecriture_inconnue(self):
        projet = Projet.creer("ar", "X")
        projet.config["ecriture"] = "morse"
        projet.enregistrer_config()
        from voixdarija.projet import ErreurProjet
        with self.assertRaises(ErreurProjet):
            Projet.charger("ar")


def ecrire_wav(chemin, secondes, sr=44100):
    n = int(secondes * sr)
    trames = [int(6000 * math.sin(2 * math.pi * 200 * i / sr)) for i in range(n)]
    with wave.open(chemin, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack(f"<{n}h", *trames))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg absent")
class TestImportTunArTTS(BaseProjet):
    def creer_corpus(self, lignes):
        source = tempfile.mkdtemp(prefix="tunartts-", dir=self.racine)
        os.makedirs(os.path.join(source, "dataset", "wav"))
        with open(os.path.join(source, "dataset", "train.tsv"), "w", encoding="utf-8") as f:
            f.write("id\taudio\tsample_rate\tspeaker\tduration\ttgt_text_without_diacritization\ttgt_text\n")
            for id_, texte, duree in lignes:
                f.write(f"{id_}\t{id_}.wav\t44100\tSP1\t{duree}\t-\t{texte}\n")
                if duree:
                    ecrire_wav(os.path.join(source, "dataset", "wav", f"{id_}.wav"), duree)
        return source

    def test_import_complet(self):
        source = self.creer_corpus([("2", "سَلَامْ", 1.0), ("10", "عَنْدُو مَنَاعَة", 1.5)])
        code, sortie, erreur = self.voix("importer", "tn", "--format", "tunartts", "--source", source)
        self.assertEqual(code, 0, erreur)
        projet = Projet.charger("tn")
        self.assertEqual(projet.config["ecriture"], "arabe")
        self.assertIn("CC BY-NC", projet.config["source"]["licence"])
        self.assertEqual([p.id for p in projet.phrases()], ["tunartts_10", "tunartts_2"])
        with wave.open(os.path.join(projet.dossier_clips, "wav", "tunartts_2.wav")) as w:
            self.assertEqual((w.getnchannels(), w.getframerate(), w.getsampwidth()), (1, 22050, 2))
            self.assertAlmostEqual(w.getnframes() / 22050, 1.0, delta=0.01)
        with open(os.path.join(projet.dossier_clips, "decoupage.json"), encoding="utf-8") as f:
            decoupage = json.load(f)
        self.assertTrue(decoupage["importe"])
        self.assertEqual(self.voix("ecouter", "tn", "--sans-ouvrir")[0], 0)
        self.assertEqual(self.voix("dataset", "tn")[0], 0)
        with open(os.path.join(projet.dossier_dataset, "metadata.csv"), encoding="utf-8") as f:
            self.assertTrue(f.readline().startswith("tunartts_10.wav|عَنْدُو مَنَاعَة|1 0 "))
        for commande in ("verifier", "decouper"):
            code, _, erreur = self.voix(commande, "tn")
            self.assertEqual(code, 1)
            self.assertIn("importé", erreur)

    def test_echec_ne_laisse_pas_de_projet(self):
        source = self.creer_corpus([("1", "سَلَامْ abc", 1.0)])
        code, _, erreur = self.voix("importer", "tn", "--format", "tunartts", "--source", source)
        self.assertEqual(code, 1)
        self.assertFalse(os.path.exists(os.path.join(self.racine, "tn")))

    def test_audio_manquant(self):
        source = self.creer_corpus([("1", "سَلَامْ", 0)])
        code, _, erreur = self.voix("importer", "tn", "--format", "tunartts", "--source", source)
        self.assertEqual(code, 1)
        self.assertIn("absents", erreur)


if __name__ == "__main__":
    unittest.main()
