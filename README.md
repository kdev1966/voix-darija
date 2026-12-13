# voix-darija

Outil pour préparer, entraîner et tester des voix de synthèse (TTS) en darija.
Premier projet de voix : celle d'Othman en darija tunisienne, pour remplacer la
voix fusha de tiny-voca dans Alrawi. Les modèles finaux tournent en local, hors
ligne, dans embedkit (ONNX Runtime).

Objectifs de l'outil : plusieurs voix (plusieurs locuteurs), des volumes
croissants (phase A : 100 phrases ; phase B : 2–3 h), plusieurs architectures
(Piper/VITS d'abord, tiny-voca ensuite). Entraînement sur Kaggle (GPU gratuit).

## Utilisation

Sans installation, depuis le dépôt (Python 3.9+ et ffmpeg) :

```
bin/voix nouveau  amina --locuteur "Amina"   # crée voix/amina/
bin/voix verifier othman     # script, phonèmes, sessions, niveaux audio
bin/voix decouper othman     # sessions -> un clip WAV par phrase + rapport
bin/voix ecouter  othman     # page HTML d'écoute, clips suspects en tête
bin/voix dataset  othman     # dataset de l'architecture du projet (Piper)
bin/voix entrainer othman    # envoie le dataset et lance l'entraînement sur Kaggle
bin/voix suivre   othman     # état du run et derniers bilans (--attendre, --journal N)
bin/voix recuperer othman    # rapatrie le modèle ONNX dans voix/othman/modeles/<date>/
```

### Kaggle

L'entraînement tourne sur Kaggle (GPU T4 gratuit, ~30 h par semaine, 12 h au
plus par run), piloté par le CLI officiel. Il demande Python 3.10+ ; on
l'installe donc à part, dans `.venv` (hors git) :

```
/usr/local/bin/python3.12 -m venv .venv
.venv/bin/pip install kaggle six
.venv/bin/kaggle auth login        # une fois : connexion dans le navigateur
```

`voix entrainer` régénère le dataset, l'envoie comme dataset **privé**
`<compte>/voix-darija-<nom>-donnees` (nouvelle version à chaque fois), produit
le notebook depuis `voixdarija/architectures/piper_kaggle.ipynb` avec les
réglages de `voix.json` et le lance (notebook **privé**
`<compte>/voix-darija-<nom>`). Il refuse de lancer si un run est déjà en cours.
`--preparer` écrit seulement `voix/<nom>/kaggle/` pour relecture, sans rien
envoyer.

Réglages dans `voix.json` (valeurs par défaut) :

```json
"entrainement": {"epochs": 1000, "lot": 16, "validation_tous_les": 10,
                 "warmstart_vocodeur": "", "garder_checkpoint": true},
"kaggle": {"compte": ""}
```

`compte` vide : celui de `kaggle auth login`. Le notebook imprime un bilan
toutes les 5 minutes, arrête le run après 30 minutes sans activité (ni
checkpoint, ni journal, ni CPU) et, à la fin, ne garde dans sa sortie que le
modèle, sa config, le journal et le dernier checkpoint. `voix recuperer`
télécharge le modèle sans le checkpoint (`--avec-checkpoint` pour l'avoir) ;
après un échec, il ne rapatrie que les journaux (dossier `<date>-echec`).

Chaque voix est un dossier de `voix/` :

```
voix/othman/
  voix.json                   locuteur, dialecte, architecture, sessions, réglages
  script.tsv                  id, texte_arabe, arabizi (phonemes : facultatif)
  script-enregistrement.md    script lu au micro
  enregistrements/            sessions enregistrées         (hors git)
  clips/                      wav/, decoupage.json, rapport (hors git)
  dataset/piper/              wav/, metadata.csv, carte     (hors git)
  ecoute.html                                               (hors git)
  kaggle/                     envoi préparé par voix entrainer (hors git)
  modeles/<date>/             modèles rapatriés                (hors git)
```

Dans `voix.json`, chaque session couvre une plage continue du script :

```json
"sessions": [
  {"fichier": "enregistrements/session-01.m4a", "phrases": ["darija_001", "darija_025"]}
]
```

`"decoupage": {}` accepte les réglages de `ReglagesDecoupage`
(`voixdarija/audio/decoupage.py`), par exemple `{"marge_s": 0.3}`.

Alertes de `decouper` : **débit** (durée de parole hors de 0,70–1,35 fois la
durée attendue : texte et audio ne correspondent peut-être pas) et **début/fin
serrés** (moins de 0,10 s de silence gardé). Une fin de mot très douce peut
passer sous le seuil de détection sans déclencher d'alerte : seule l'écoute
le garantit.

## Structure du code

```
voixdarija/                 bibliothèque standard + ffmpeg
  cli.py                      commande voix
  projet.py                   projets de voix (voix.json, script, sessions)
  verification.py             contrôles audio avant découpage
  clips.py                    découpage des sessions, decoupage.json, rapport
  ecoute.py                   page d'écoute
  kaggle.py                   dataset et notebook Kaggle par le CLI officiel
  phonemes/tunisien.py        arabizi -> phonèmes, darija tunisienne
  audio/decoupage.py          détection de parole et découpage en phrases
  architectures/piper.py      dataset Piper (phoneme_ids), notebook Kaggle
  architectures/piper_kaggle.ipynb   modèle du notebook d'entraînement
tests/                      tests unitaires et de non-régression
  reference/                  dataset de référence (phase A, 2026-12-13)
  outils/faux_kaggle.py       faux CLI Kaggle pour les tests
kaggle/                     mode d'emploi manuel de la phase A (historique)
```

Les enregistrements, les WAV et les modèles ne sont jamais versionnés
(voir `.gitignore`).

## Tests

```
python3 -m unittest discover -s tests -t . -v
```

Le test de non-régression audio redécoupe les vrais enregistrements
(`voix/othman/enregistrements/`) et vérifie que l'outil redonne exactement le
dataset de la phase A (métadonnées, carte des symboles, bornes au centième de
seconde, longueur de chaque WAV). Il est ignoré si les enregistrements ou
ffmpeg sont absents.

## Historique

- 2026-12-13 : script de 100 phrases et 4 sessions enregistrées ; dataset et
  notebook Kaggle préparés par Muse (Meta AI). Ses deux scripts, retrouvés
  ensuite, reproduisent le dataset à l'identique ; ils sont devenus le paquet
  `voixdarija`. Choix d'architecture : voir `ARCHITECTURE.md`.
- Phase A sur Kaggle : l'entraînement fonctionne sur un seul GPU (le mode
  multi-GPU plante), avec validation toutes les 10 epochs (sinon la note UTMOS
  sur CPU domine et 1 000 epochs prennent ~10 h).
