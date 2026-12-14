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
bin/voix entrainer othman --reprendre   # repart du dernier checkpoint rapatrié
bin/voix enchainer othman    # un passage : suivre, récupérer, reprendre ou s'arrêter
bin/voix tester   othman     # fait parler le modèle, en local (WAV dans <modèle>/essais/)
bin/voix tester   othman "aslema, chnoua a7welek?" --ecouter
bin/voix importer tunartts --format tunartts --source sources/tunartts
```

### Corpus importés

Un corpus déjà découpé (une phrase par fichier) devient un projet de voix
avec `voix importer` : script, clips à 22 050 Hz mono et `decoupage.json`
sont écrits directement ; `verifier` et `decouper` ne s'appliquent pas, la
suite (`ecouter`, `dataset`, `entrainer`, `tester`) est la même. La
provenance et la licence sont notées dans `voix.json` (« source »). Les corpus
téléchargés vont dans `sources/` (hors git).

Format disponible : `tunartts` —
[TunArTTS](https://huggingface.co/datasets/Elyadata/TunArTTS) (Elyadata,
LREC-COLING 2024) : 3 h, un locuteur, arabe tunisien vocalisé à la main.
**Licence CC BY-NC 4.0 : une voix entraînée dessus reste non commerciale et
doit citer le corpus.**

### Écriture

`"ecriture"` dans `voix.json` : `arabizi` (colonne `arabizi` du script,
défaut) ou `arabe` (colonne `texte_arabe`, texte vocalisé ; convertisseur
`voixdarija/phonemes/tunisien_arabe.py`, qui distingue les emphatiques).
`voix tester` reconnaît l'écriture de chaque texte d'après ses lettres.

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
                 "warmstart_vocodeur": "", "garder_checkpoint": true,
                 "duree_max_h": 11.0, "progres_min_val_mel": 0.01,
                 "patience_sessions": 2, "marge_quota_h": 0.5,
                 "session_min_h": 2.0},
"kaggle": {"compte": ""}
```

`duree_max_h` : l'entraînement s'arrête proprement au bout de ce temps (une
session GPU Kaggle est coupée à 12 h), puis exporte le modèle et garde le
dernier checkpoint. Elle est ramenée au quota GPU restant moins
`marge_quota_h` ; sous `session_min_h`, rien n'est lancé (voir « Coûts »).

`compte` vide : celui de `kaggle auth login`. Si la connexion expire (le
jeton OAuth ne dure pas toute une nuit), `voix` le signale :
`.venv/bin/kaggle auth login --force`. Le notebook imprime un bilan
toutes les 5 minutes, arrête le run après 30 minutes sans activité (ni
checkpoint, ni journal, ni CPU) ou une installation de plus de 30 minutes
par commande, écrit la sortie de l'installation dans `installation.log`
(le journal en direct de Kaggle s'arrête à 600 lignes) et, à la fin, ne garde dans sa sortie que le
modèle, sa config, le journal et le dernier checkpoint. `voix recuperer`
télécharge le modèle sans le checkpoint (`--avec-checkpoint` pour l'avoir) ;
après un échec, il ne rapatrie que les journaux (dossier `<date>-echec`).

### Reprendre un entraînement (sessions de 12 h)

Une session Kaggle ne dépasse pas 12 h ; au-delà, on reprend :

```
bin/voix recuperer tunartts --avec-checkpoint   # modèle + <voix>-last.ckpt (~800 Mo)
bin/voix entrainer tunartts --reprendre         # repart du checkpoint le plus récent
```

`--reprendre` prend le `darija-<nom>-last.ckpt` le plus récent de
`voix/<nom>/modeles/` (`--checkpoint CHEMIN` pour en choisir un) et l'envoie,
avec l'historique `metriques.json`, dans un second dataset **privé**
`<compte>/voix-darija-<nom>-reprise`. Le dataset audio, déjà sur Kaggle,
n'est pas renvoyé : la reprise n'a besoin ni de l'audio ni du script. Le
notebook reçoit les deux datasets et passe `--ckpt_path` à Piper : epoch,
optimiseurs et taux d'apprentissage repartent d'où ils étaient, et `epochs`
reste la cible **totale**. Avant de reprendre, le notebook retire du
checkpoint l'état du chronomètre de Lightning (`--trainer.max_time`), sans
quoi la session reprise s'arrêterait aussitôt, son temps étant déjà écoulé.
Un checkpoint déjà envoyé (marqueur `session.json`) n'est pas renvoyé.

À la fin de chaque session, le notebook écrit `metriques.json` (gardé dans
la sortie, rapatrié par `voix recuperer`) : epochs faites au total, meilleur
val_mel, durée, et l'historique des sessions précédentes.

### Enchaîner les sessions (GitHub Actions)

Le workflow `.github/workflows/entrainement-kaggle.yml` enchaîne les
sessions sans le Mac. Deux fois par heure (à :17 et :47, hors du début
d'heure où GitHub peut abandonner des déclenchements planifiés), il lance
`voix enchainer <voix>`, qui fait un seul passage :

| Situation sur Kaggle | Action | Code |
|---|---|---|
| run en file ou en cours | rien | 0 |
| run terminé, cible non atteinte | télécharge le checkpoint, `--reprendre` | 0 |
| run terminé, quota GPU restant < `session_min_h` (2 h) + `marge_quota_h` (0,5 h) | rien, attend le renouvellement hebdomadaire | 0 |
| `epochs` atteint | s'arrête | 2 |
| val_mel stable : gain du meilleur val_mel < `progres_min_val_mel` (1 %) pendant `patience_sessions` (2) sessions de suite | s'arrête | 2 |
| run en échec, ou session sans aucune epoch gagnée | journaux rapatriés, s'arrête | 3 |
| erreur de l'outil (connexion, quota, réseau) | rien, nouvel essai au passage suivant | 1 |

Sur les codes 2 et 3, le workflow se désactive lui-même. Le code 3 marque
le run en échec : GitHub envoie alors un courriel. Le résumé de chaque
passage s'affiche sur la page du run. `metriques.json`, les journaux et
`lancement.json` y sont gardés 30 jours comme artefact. Ni l'audio, ni les
modèles, ni le checkpoint ne sont commités ni gardés : le checkpoint ne fait
que transiter par le runner. `patience_sessions: 0` désactive l'arrêt sur
val_mel.

Mise en place, une fois :

1. **Fusionner dans `main`** : GitHub ne déclenche les workflows planifiés
   que sur la branche par défaut.
2. **Compte Kaggle dans `voix.json`** : `"kaggle": {"compte": "<compte>"}`
   dans `voix/<voix>/voix.json`, à commiter. Ce nom n'est pas un secret.
3. **Secret `KAGGLE_API_TOKEN`**, à créer soi-même. Sur kaggle.com, dans
   Settings, section API, créer un jeton d'API. Puis, sur GitHub, aller dans
   Settings → Secrets and variables → Actions → New repository secret, avec
   le nom `KAGGLE_API_TOKEN` et le jeton pour valeur. Avec `gh`, la commande
   `gh secret set KAGGLE_API_TOKEN` demande la valeur sans l'écrire dans
   l'historique du terminal. Le jeton ne va jamais dans le dépôt ni dans
   `voix.json`.
4. **Variable `VOIX_ENCHAINEE`** : le nom du projet, par exemple
   `gh variable set VOIX_ENCHAINEE --body tunartts`. Sans elle, le workflow
   ne fait rien.
5. **Première session depuis le Mac**, qui seul a l'audio :
   `bin/voix entrainer tunartts`. Le Mac peut ensuite être éteint.
6. Facultatif : vérifier tout de suite avec Actions → « Entraînement Kaggle
   enchaîné » → Run workflow.

À la fin, rapatrier le modèle depuis le Mac avec `bin/voix recuperer <voix>`.
Seule la sortie de la dernière session reste sur Kaggle : les modèles ONNX
intermédiaires ne sont pas gardés. Pour relancer après un arrêt, réactiver le
workflow avec `gh workflow enable entrainement-kaggle.yml`.

Coûts à connaître :

- GitHub facture chaque passage au moins 1 minute, soit environ 1 440 min
  par mois à 48 passages par jour. L'offre gratuite d'un dépôt privé en
  compte 2 000.
- Le quota GPU Kaggle (~30 h par semaine) ne permet qu'environ 2 sessions de
  11 h par semaine. Une session coupée par le quota ne rend rien (ni modèle,
  ni checkpoint) : avant chaque lancement, `voix entrainer` et `voix
  enchainer` lisent le quota restant (`kaggle quota`) et ramènent la durée
  de la session à « quota restant − `marge_quota_h` ». En dessous de
  `session_min_h`, rien n'est lancé : `voix entrainer` s'arrête avec un
  message, `voix enchainer` attend le renouvellement (date donnée par
  Kaggle) et relance au premier passage qui suit.

### Structure d'un projet de voix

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
  kaggle/                     envoi préparé par voix entrainer (hors git) :
                              donnees/, notebook/, reprise/, lancement.json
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

### Tester un modèle

`voix tester` synthétise en local, hors ligne, avec ONNX Runtime (comme
embedkit) : même chaîne que l'entraînement (arabizi → phonèmes → ids avec la
carte du `.onnx.json`). Sans texte, il prend les premières phrases du script,
à comparer aux vrais clips. Un son jamais entendu à l'entraînement est
refusé avec un message clair. ONNX Runtime s'installe dans `.venv`
(`voix tester` l'y utilise tout seul) :

```
.venv/bin/pip install onnxruntime numpy
```

`--lent 1.2` ralentit le débit (length_scale), `--modele` choisit un modèle
précis, `--ecouter` joue les WAV.

## Structure du code

```
voixdarija/                 bibliothèque standard + ffmpeg
  cli.py                      commande voix
  projet.py                   projets de voix (voix.json, script, sessions)
  verification.py             contrôles audio avant découpage
  clips.py                    découpage des sessions, decoupage.json, rapport
  ecoute.py                   page d'écoute
  kaggle.py                   dataset et notebook Kaggle par le CLI officiel
  enchainement.py             relancer ou s'arrêter après une session (metriques.json)
  synthese.py                 inférence ONNX Runtime d'un modèle Piper
  phonemes/tunisien.py        arabizi -> phonèmes, darija tunisienne
  phonemes/tunisien_arabe.py  arabe vocalisé -> phonèmes, darija tunisienne
  importation.py              import d'un corpus déjà découpé (TunArTTS)
  audio/decoupage.py          détection de parole et découpage en phrases
  architectures/piper.py      dataset Piper (phoneme_ids), notebook Kaggle
  architectures/piper_kaggle.ipynb   modèle du notebook d'entraînement
tests/                      tests unitaires et de non-régression
  reference/                  dataset de référence (phase A, 2026-12-13)
  outils/faux_kaggle.py       faux CLI Kaggle pour les tests
kaggle/                     mode d'emploi manuel de la phase A (historique)
.github/workflows/entrainement-kaggle.yml   enchaînement planifié des sessions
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
- 2026-12-14 : phase A entraînée par l'outil (`voix entrainer`, relancé une
  fois depuis le site après 40 min de file d'attente) : 1 000 epochs en 2 h 02
  sur T4, val_mel 0,85 → 0,50. Modèle de 60 Mo ; synthèse locale ~0,06× le
  temps réel sur un MacBook Pro Intel de 2015.
