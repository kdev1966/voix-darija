# voix-darija

Outil pour préparer, entraîner et tester des voix de synthèse (TTS) en darija.
Premier projet de voix : celle d'Othman en darija tunisienne, pour remplacer la
voix fusha de tiny-voca dans Alrawi. Les modèles finaux tournent en local, hors
ligne, dans embedkit (ONNX Runtime).

Objectifs de l'outil : plusieurs voix (plusieurs locuteurs), des volumes
croissants (phase A : 100 phrases ; phase B : 2–3 h), plusieurs architectures
(Piper/VITS d'abord, tiny-voca ensuite). Entraînement sur Kaggle (GPU gratuit).

## Structure

```
voix-darija/
  voixdarija/                 le paquet Python (bibliothèque standard + ffmpeg)
    script.py                   lecture du script de phrases (TSV)
    phonemes/tunisien.py        arabizi -> phonèmes, darija tunisienne
    audio/decoupage.py          détection de parole et découpage en phrases
    architectures/piper.py      dataset Piper (phoneme_ids), rapport de découpage
  tests/                      tests unitaires et de non-régression
    reference/                  dataset de référence (phase A, 2026-12-13)
  script/                     script d'enregistrement des 100 phrases test
  dataset/                    phonèmes des 100 phrases (TSV)
  kaggle/                     notebook d'entraînement Piper
  enregistrements/            enregistrements originaux (hors git)
  modele/                     modèles ONNX (hors git)
```

Les enregistrements, les WAV et les modèles ne sont jamais versionnés
(voir `.gitignore`).

## Tests

```
python3 -m unittest discover -s tests -t . -v
```

Le test de non-régression audio redécoupe les vrais enregistrements et vérifie
que l'outil redonne exactement le dataset de la phase A (métadonnées, carte des
symboles, bornes au centième de seconde, longueur de chaque WAV). Il est ignoré
si `enregistrements/` ou ffmpeg sont absents.

## Historique

- 2026-12-13 : script de 100 phrases et 4 sessions enregistrées ; dataset et
  notebook Kaggle préparés par Muse (Meta AI). Ses deux scripts, retrouvés
  ensuite, reproduisent le dataset à l'identique ; ils sont devenus le paquet
  `voixdarija`. Choix d'architecture : voir `ARCHITECTURE.md`.
- Phase A sur Kaggle : l'entraînement fonctionne sur un seul GPU (le mode
  multi-GPU plante), avec validation toutes les 10 epochs (sinon la note UTMOS
  sur CPU domine et 1 000 epochs prennent ~10 h).
