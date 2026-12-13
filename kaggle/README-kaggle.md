# Phase A sur Kaggle — mode d'emploi

> **Historique.** Mode d'emploi manuel écrit par Muse. Remplacé par
> `voix entrainer` / `voix suivre` / `voix recuperer` (voir le README) ; le
> notebook est devenu `voixdarija/architectures/piper_kaggle.ipynb`.

Préparé le 2026-12-13. **Rien n'est envoyé sur Kaggle sans le feu vert d'Othman.**

## Contenu de l'archive `voix-darija-piper-phase-a.zip`
- `metadata.csv` — 100 phrases, format Piper `phoneme_ids`
  (`fichier|arabizi|ids`, motif BOS PAD (phonème PAD)* EOS)
- `phoneme_id_map.json` — 52 symboles (_=0, ^=1, $=2, puis nos phonèmes darija)
- `wav/darija_001.wav` … `darija_100.wav` — mono 22 050 Hz, ~4,4 min au total
- `rapport-decoupage.md` — durées phrase par phrase, 4 phrases à écouter en priorité
- `voix-darija-phase-a.ipynb` — le notebook d'entraînement

## Étapes (sur ton compte Kaggle gratuit)
1. Créer un dataset **privé** depuis le zip, puis un notebook, Add Input → ce dataset.
2. Importer/ouvrir `voix-darija-phase-a.ipynb`, régler GPU T4 + Internet activé.
3. Exécuter les cellules dans l'ordre : vérification du dataset, installation
   Piper, entraînement (1 000 epochs par défaut, de zéro), export ONNX.
4. Télécharger `darija-othman-medium.onnx` + `.onnx.json` depuis `/kaggle/working`
   et les déposer dans `voix-darija/modele/` sur le MacBook.

## Points de vigilance
- Warmstart vocodeur optionnel (`VOCODER_WARMSTART_CKPT` dans le notebook) :
  seulement avec un checkpoint dont la chaîne de licence est propre,
  jamais la base « lessac » (recherche uniquement).
- Code d'entraînement Piper GPL-3.0 : outil Kaggle uniquement, inférence
  ensuite par notre propre code ONNX Runtime (embedkit).
- En cas d'erreur : copier le message complet, ne pas relancer au hasard.
