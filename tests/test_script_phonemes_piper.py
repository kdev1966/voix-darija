"""Tests sans audio : phonèmes, carte des symboles et metadata Piper.

Référence : le dataset produit par les scripts de Muse le 2026-12-13
(tests/reference/), qui a servi aux runs Kaggle de la phase A.
"""
import json
import os
import unittest

from voixdarija.architectures import piper
from voixdarija.phonemes import convertisseur, tunisien
from voixdarija.script import lire_script

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(RACINE, "tests", "reference")
TSV = os.path.join(RACINE, "dataset", "phonemes-100-phrases.tsv")


class TestPhonemesTunisien(unittest.TestCase):
    def test_reproduit_le_tsv_de_reference(self):
        for p in lire_script(TSV):
            with self.subTest(phrase=p.id):
                self.assertEqual(" ".join(tunisien.phonemize(p.arabizi)), p.phonemes)

    def test_digraphes_chiffres_et_prosodie(self):
        self.assertEqual(tunisien.phonemize("sbe7 el khir, kifech asba7t el youm?"),
                         "s b e ħ | e l | x i r | k i f e ʃ | a s b a ħ t | e l | j u m ?".split())

    def test_gemination(self):
        self.assertEqual(tunisien.phonemize_word("hayya"), ["h", "a", "j:", "a"])

    def test_symbole_inconnu(self):
        with self.assertRaises(ValueError):
            tunisien.phonemize_word("çava")

    def test_registre_des_dialectes(self):
        self.assertIs(convertisseur("tunisien"), tunisien.phonemize)
        with self.assertRaises(ValueError):
            convertisseur("klingon")


class TestPiperSansAudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.phrases = lire_script(TSV)
        cls.id_map = piper.construire_id_map(cls.phrases)

    def test_carte_des_symboles_identique(self):
        with open(os.path.join(REFERENCE, "phoneme_id_map.json"), encoding="utf-8") as f:
            self.assertEqual(self.id_map, json.load(f))

    def test_ids_identiques_a_metadata_de_reference(self):
        with open(os.path.join(REFERENCE, "metadata.csv"), encoding="utf-8") as f:
            reference = f.read().splitlines()
        produit = [f"{p.id}.wav|{p.arabizi}|"
                   + " ".join(str(i) for i in piper.ids_phrase(p, self.id_map))
                   for p in self.phrases]
        self.assertEqual(produit, reference)

    def test_motif_bos_pad_eos(self):
        ids = piper.ids_phrase(self.phrases[0], self.id_map)
        self.assertEqual(ids[:2], [1, 0])
        self.assertEqual(ids[-1], 2)
        self.assertTrue(all(i == 0 for i in ids[1:-1:2]))


if __name__ == "__main__":
    unittest.main()
