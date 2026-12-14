"""Tests du découpage sur des données synthétiques (sans fichier audio)."""
import unittest

from voixdarija.audio.decoupage import ReglagesDecoupage, detecter_rafales, partitionner


class TestPartitionner(unittest.TestCase):
    def test_regroupe_une_hesitation_dans_sa_phrase(self):
        # 3 phrases attendues, 4 rafales : la phrase 2 contient une courte
        # pause interne (0,25 s), les phrases sont séparées par 1,5 s.
        raf = [(0.0, 2.0), (3.5, 4.5), (4.75, 5.5), (7.0, 9.0)]
        groupes, debit = partitionner(raf, [20, 17, 20])
        self.assertEqual(groupes, [(0, 1), (1, 3), (3, 4)])
        self.assertAlmostEqual(debit, 5.75 / 57)

    def test_refuse_moins_de_rafales_que_de_phrases(self):
        with self.assertRaises(ValueError):
            partitionner([(0.0, 1.0)], [5, 5])


class TestDetecterRafales(unittest.TestCase):
    def test_deux_rafales_separees_par_un_silence(self):
        r = ReglagesDecoupage(sr_vad=1000)        # trames de 20 échantillons
        silence, parole = [0] * 500, [8000, -8000] * 250
        ech = silence + parole + silence + parole + silence
        raf, bruit, seuil = detecter_rafales(ech, r)
        self.assertEqual(len(raf), 2)
        self.assertAlmostEqual(raf[0][0], 0.5)
        self.assertAlmostEqual(raf[0][1], 1.0)
        self.assertEqual(seuil, r.seuil_min_db)   # bruit nul -> seuil plancher


if __name__ == "__main__":
    unittest.main()
