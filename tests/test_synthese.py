"""Synthèse locale : texte → ids (bibliothèque standard), puis inférence réelle.

L'inférence (`voix tester`) n'est testée que si le modèle de la phase A et
.venv (onnxruntime) sont présents, comme la non-régression audio.
"""
import json
import os
import shutil
import tempfile
import unittest
import wave

from voixdarija.cli import main
from voixdarija.projet import ErreurProjet
from voixdarija.synthese import charger_modele, dernier_modele, ids_texte

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARTE = {"_": 0, "^": 1, "$": 2, " ": 3, "s": 4, "a": 5, "l": 6, "e": 7, "m": 8, "?": 9}
MODELE_A = os.path.join(RACINE, "voix", "othman", "modeles", "20261213-2218")
VENV = os.path.join(RACINE, ".venv", "bin", "python")


class TestIdsTexte(unittest.TestCase):
    def test_motif_piper(self):
        phonemes, ids = ids_texte("salem salem?", "tunisien", CARTE)
        self.assertEqual(phonemes, ["s", "a", "l", "e", "m", "|", "s", "a", "l", "e", "m", "?"])
        self.assertEqual(ids[:2], [1, 0])
        self.assertEqual(ids[-1], 2)
        self.assertEqual(ids[2::2][:-1], [4, 5, 6, 7, 8, 3, 4, 5, 6, 7, 8, 9])
        self.assertTrue(all(i == 0 for i in ids[3:-1:2]))

    def test_son_jamais_entendu(self):
        with self.assertRaises(ErreurProjet) as e:
            ids_texte("chbik", "tunisien", CARTE)
        self.assertIn("absent", str(e.exception))

    def test_texte_invalide(self):
        for texte in ("voix", "", "!!!"):
            with self.subTest(texte=texte), self.assertRaises(ErreurProjet):
                ids_texte(texte, "tunisien", CARTE)


class TestChoixModele(unittest.TestCase):
    def setUp(self):
        self.dossier = tempfile.mkdtemp(prefix="voixdarija-modeles-")

    def tearDown(self):
        shutil.rmtree(self.dossier)

    def creer(self, nom, avec_onnx=True):
        d = os.path.join(self.dossier, nom)
        os.makedirs(d)
        if avec_onnx:
            open(os.path.join(d, "v.onnx"), "wb").close()
            with open(os.path.join(d, "v.onnx.json"), "w") as f:
                json.dump({"audio": {"sample_rate": 22050},
                           "phoneme_id_map": {"_": [0], "^": [1], "$": [2]}}, f)
        return d

    def test_le_plus_recent_hors_echecs(self):
        self.creer("20261201-1000")
        attendu = self.creer("20261210-0900")
        self.creer("20261212-0800-echec", avec_onnx=False)
        self.creer("20261213-0700", avec_onnx=False)
        self.assertEqual(dernier_modele(self.dossier), attendu)

    def test_aucun_modele(self):
        with self.assertRaises(ErreurProjet):
            dernier_modele(self.dossier)

    def test_carte_et_reglages(self):
        modele = charger_modele(self.creer("m"))
        self.assertEqual(modele.id_map, {"_": 0, "^": 1, "$": 2})
        self.assertEqual(modele.sample_rate, 22050)
        self.assertEqual(modele.reglages["noise_scale"], 0.667)


@unittest.skipUnless(os.path.exists(MODELE_A) and os.path.exists(VENV),
                     "modèle de la phase A ou .venv absents")
class TestTesterReel(unittest.TestCase):
    def test_tester_produit_de_la_parole(self):
        sortie = tempfile.mkdtemp(prefix="voixdarija-essais-")
        try:
            code = main(["tester", "othman", "aslema, chnoua a7welek?", "--modele", MODELE_A,
                         "--sortie", sortie])
            self.assertEqual(code, 0)
            with wave.open(os.path.join(sortie, "essai-01.wav")) as w:
                self.assertEqual((w.getnchannels(), w.getframerate(), w.getsampwidth()),
                                 (1, 22050, 2))
                duree = w.getnframes() / w.getframerate()
                donnees = w.readframes(w.getnframes())
            self.assertTrue(0.5 < duree < 5, duree)
            self.assertGreater(max(abs(int.from_bytes(donnees[i:i + 2], "little", signed=True))
                                   for i in range(0, len(donnees), 2)), 1000)
        finally:
            shutil.rmtree(sortie)


if __name__ == "__main__":
    unittest.main()
