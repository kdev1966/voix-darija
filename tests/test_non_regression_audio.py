"""Non-régression sur les vrais enregistrements : l'outil doit redonner le
dataset produit par les scripts de Muse le 2026-12-13.

Ignoré si les enregistrements (hors git) ou ffmpeg sont absents.
- metadata.csv, phoneme_id_map.json : identiques octet pour octet ;
- rapport de découpage (bornes au centième de seconde) : identique ;
- WAV : même nombre d'échantillons. Le contenu peut différer d'une unité sur
  quelques échantillons selon la version de ffmpeg (constaté : 8 fichiers sur
  100, 1 ou 2 échantillons, écart 1) ; si l'archive de référence est présente,
  on vérifie que l'écart ne dépasse pas 1.
"""
import array
import json
import os
import shutil
import tempfile
import unittest
import wave
import zipfile

from voixdarija.architectures import piper
from voixdarija.script import lire_script

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(RACINE, "tests", "reference")
ENREGISTREMENTS = os.path.join(RACINE, "enregistrements")
ARCHIVE = os.path.join(RACINE, "kaggle", "voix-darija-piper-phase-a.zip")
SESSIONS = [os.path.join(ENREGISTREMENTS, f"session-0{n}.m4a") for n in range(1, 5)]


def tableaux(rapport: str) -> str:
    """Partie du rapport à partir de la première session (sans l'en-tête daté)."""
    return rapport[rapport.index("\n## Session"):]


def echantillons(donnees: bytes) -> array.array:
    import io
    with wave.open(io.BytesIO(donnees)) as w:
        return array.array("h", w.readframes(w.getnframes()))


@unittest.skipUnless(all(os.path.exists(s) for s in SESSIONS) and shutil.which("ffmpeg"),
                     "enregistrements ou ffmpeg absents")
class TestNonRegressionAudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sortie = tempfile.mkdtemp(prefix="voixdarija-test-")
        phrases = lire_script(os.path.join(RACINE, "dataset", "phonemes-100-phrases.tsv"))
        sessions = [(s, i * 25, (i + 1) * 25) for i, s in enumerate(SESSIONS)]
        cls.resume = piper.ecrire_dataset(phrases, sessions, cls.sortie)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.sortie)

    def lire(self, dossier, nom):
        with open(os.path.join(dossier, nom), encoding="utf-8") as f:
            return f.read()

    def test_metadata_et_carte_identiques(self):
        for nom in ("metadata.csv", "phoneme_id_map.json"):
            with self.subTest(fichier=nom):
                self.assertEqual(self.lire(self.sortie, nom), self.lire(REFERENCE, nom))

    def test_bornes_de_decoupage_identiques(self):
        self.assertEqual(tableaux(self.lire(self.sortie, "rapport-decoupage.md")),
                         tableaux(self.lire(REFERENCE, "rapport-decoupage.md")))

    def test_wav_meme_longueur(self):
        with open(os.path.join(REFERENCE, "wav.json"), encoding="utf-8") as f:
            reference = json.load(f)
        for nom, attendu in reference.items():
            with self.subTest(wav=nom), wave.open(os.path.join(self.sortie, "wav", nom)) as w:
                self.assertEqual(w.getnframes(), attendu["echantillons"])
                self.assertEqual((w.getnchannels(), w.getframerate(), w.getsampwidth()),
                                 (1, 22050, 2))

    @unittest.skipUnless(os.path.exists(ARCHIVE), "archive de référence absente")
    def test_wav_ecart_au_plus_un(self):
        with zipfile.ZipFile(ARCHIVE) as z:
            for nom in sorted(os.listdir(os.path.join(self.sortie, "wav"))):
                with self.subTest(wav=nom):
                    ref = echantillons(z.read(f"dataset/piper/wav/{nom}"))
                    with open(os.path.join(self.sortie, "wav", nom), "rb") as f:
                        produit = echantillons(f.read())
                    self.assertEqual(len(produit), len(ref))
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(produit, ref)), 1)

    def test_resume(self):
        self.assertEqual(self.resume["phrases"], 100)
        self.assertEqual(self.resume["symboles"], 52)
        self.assertEqual(self.resume["a_ecouter"],
                         ["darija_021", "darija_027", "darija_059", "darija_082"])


if __name__ == "__main__":
    unittest.main()
