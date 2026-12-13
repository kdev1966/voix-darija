# Voix darija — choix d'architecture et front-end phonétique v0

Préparé le 2026-12-13, pendant l'enregistrement des sessions, comme promis.
À ranger à la racine de `voix-darija/` sur le MacBook.

## Correction importante sur le volume

Les 100 phrases du script font 584 mots. À ton rythme d'échantillon
(5 phrases = 20,7 s), cela donne **environ 7 minutes d'audio**, pas 15–20.
La session 01 (phrases 1–25) fera donc ~1 min 45, pas 3–4 minutes.

Conséquence : les 100 phrases valident **la chaîne complète**
(enregistrement → découpage → phonèmes → entraînement Kaggle → ONNX →
écoute dans Alrawi). Elles ne permettent pas de juger la qualité finale
de la voix. Pour une voix utilisable, il faudra ensuite un script v2
beaucoup plus grand (voir « Plan en deux phases »).

## Recommandation : deux phases, pas un seul pari

### Phase A — test de chaîne avec Piper / VITS (dès les 100 phrases)

- Architecture VITS, export ONNX, inférence CPU rapide, modèle ~60 Mo
  en qualité « medium » (22 050 Hz).
- Avantage décisif à petit volume : VITS apprend lui-même l'alignement
  texte/audio, aucun aligneur externe à construire pour la darija.
- Piper accepte des **phonèmes personnalisés** (`--data.phoneme_type text`
  ou les ids de phonèmes directement), donc notre front-end darija
  ci-dessous remplace espeak-ng, qui ne connaît que les règles du fusha.
  Source : https://raw.githubusercontent.com/OHF-Voice/piper1-gpl/main/docs/TRAINING.md
- Démarrage : warmstart du vocodeur depuis un checkpoint à licence propre
  (domaine public / CC0 / CC BY), **jamais** la base « lessac », dont la
  licence est limitée à la recherche et contaminerait la voix.
  Le code d'entraînement Piper est GPL-3.0 : il reste un outil
  d'entraînement sur Kaggle, il n'entre ni dans embedkit ni dans Alrawi ;
  l'inférence se fera par notre propre code ONNX Runtime.
- Attendu honnête avec 7 minutes : une voix reconnaissable et
  intelligible sur des phrases proches du script, robotique ailleurs.
  C'est un test de chaîne réussi, pas un échec de qualité.

### Phase B — voix finale : comparer tiny-voca darija et Piper complet

Une fois 2–3 heures enregistrées (script v2), entraîner les deux et
choisir à l'écoute, sur les mêmes phrases jamais enregistrées :

1. **tiny-voca darija, de zéro** — même architecture que la voix fusha
   actuelle d'embedkit : 4,5 M de paramètres, ~21 Mo ONNX, 24 kHz,
   ~200× temps réel sur CPU, code Apache-2.0, aucune licence héritée
   puisque les enregistrements sont les tiens. L'intégration embedkit
   serait quasi gratuite (même interface tokens/stress/voice).
   Risques : la version fusha a été entraînée sur ~89 h synthétiques et
   l'original anglais sur 17,6 h ; avec 2–3 h réelles, la convergence
   n'est pas garantie. Et tiny-voca exige des **durées de phonèmes**
   issues d'un alignement forcé : il faudra un aligneur darija
   (modèle wav2vec2/MMS arabe en étiquetage seulement, ou alignement
   CTC maison) — c'est le vrai travail de la phase B.
   Sources : https://hf.yi-lab.net/oddadmix/tiny-voca-arabic ,
   https://github.com/n4ze3m/tiny-voca
2. **Piper / VITS entraîné plus long** sur les mêmes 2–3 h : vocodeur
   neuronal plus naturel, mais modèle plus gros et interface embedkit
   nouvelle (phoneme ids + scales).

Critère de choix : intelligibilité sur phrases BD inédites d'abord,
naturel ensuite, taille/vitesse en dernier. Si tiny-voca est
intelligible, il gagne par l'intégration et la licence.

### Écartés, et pourquoi

- **F5-TTS / silma-derja / XTTS** : poids CC-BY-NC ou équivalent
  (non commercial), ~1,35 Go, inférence pensée GPU. Contraires aux
  règles d'embedkit (refus du non-commercial par défaut) et au CPU du
  Mac 2015. Source : https://www.runpod.io/blog/clone-your-voice-f5-tts
- **Matcha-TTS** : MIT et export ONNX possibles, mais vocodeur séparé
  à entraîner et alignement à fournir, sans avantage sur VITS ici.
  Source : https://huggingface.co/trinhtuyen201/Matcha-TTS

### Budget Kaggle

Compte gratuit : GPU T4 x2 (16 Go chacune), environ 30 h/semaine,
sessions de 12 h maximum, ~20 Go de sortie sauvegardée. Largement
assez pour la phase A (quelques heures) et pour un entraînement
phase B découpé en sessions avec checkpoints repris.
Source : https://fastero.com/blog/kaggle-gpu
À vérifier sur ton compte avant le premier run (quota exact, téléphone
vérifié) — je n'ai pas accès à ton Kaggle.

## Front-end phonétique v0 (fait, testé sur les 100 phrases)

Fichiers dans `dataset/` :

- `phonemes_darija.py` — convertisseur arabizi → phonèmes, sans
  dépendance. Gère les digraphes (ch, kh, gh, dh, th), les chiffres
  arabizi (2 ʔ, 3 ʕ, 5 x, 7 ħ, 9 q), le ڨ = g, `ou` = u, les
  géminées (consonne doublée → `:`), et les marqueurs ? / ! finaux.
- `phonemes-100-phrases.tsv` — les 100 phrases converties :
  2 409 phonèmes, 46 symboles réellement utilisés.

Exemple : `sbe7 el khir, kifech asba7t el youm?`
→ `s b e ħ | e l | x i r | k i f e ʃ | a s b a ħ t | e l | j u m ?`

### Ce que l'audit des 100 phrases a trouvé (à corriger dans la
transcription, jamais dans l'audio — tu peux enregistrer tranquille)

1. **Emphatiques absentes** : ṭ ḍ ṣ ẓ ne sont pas distinguées de
   t d s ð dans l'arabizi actuel. Le modèle apprendra une moyenne.
   Avant la phase B, il faudra enrichir la transcription (ex. `T D S`
   majuscules) — et donc **geler l'inventaire de phonèmes avant
   l'entraînement final**, car ajouter un symbole après coup impose
   de réentraîner l'embedding.
2. **Sons rares** : g (ڨ) n'apparaît que 2 fois, ʔ 4 fois, z et θ
   16 fois. Le script v2 devra équilibrer la couverture, surtout ڨ,
   qui est une signature de la darija.
3. **Incohérences de notation** : خ écrit `kh` et `5` ; longueur des
   voyelles et accent notés partiellement. Le convertisseur accepte
   les deux, mais la transcription canonique doit choisir.
4. **Emprunts français** : `code`, `internet` sont traités par
   exceptions explicites dans le convertisseur, à valider par toi
   (prononciation réelle dans ta bouche).

### Le point dur restant : du texte des bulles aux phonèmes

En production, Alrawi lira des bulles en écriture arabe non voyellée.
Aucun diacritiseur fusha (CATT, déjà dans embedkit) ne voyellera
correctement la darija. Voie v1 réaliste, dans l'ordre :

1. dictionnaire darija construit à partir du script enregistré et
   enrichi mot à mot (chaque bulle relue avant génération vidéo) ;
2. règles darija par-dessus le convertisseur fusha existant
   (ڨ → g, négation ma…ch, préfixes verbaux n-/t-/y-, etc.) ;
3. repli CATT + règles fusha pour les mots inconnus, signalés dans
   l'éditeur Alrawi pour correction manuelle avant synthèse.

Autrement dit : au début, la voix parlera juste sur les mots qu'on lui
a appris, et l'éditeur dira lesquels il ne connaît pas encore. C'est
le même principe que le reste d'Alrawi : niveau 0 honnête, pas de magie.

## Prochain pas

1. Toi : session 01 (phrases 1–25), envoi ici, je vérifie.
2. Moi, dès les 4 sessions reçues : découpage phrase par phrase,
   dataset au format Piper (wav + phonèmes), notebook Kaggle phase A
   prêt à lancer sur ton compte — rien ne part sur Kaggle sans ton feu vert.
3. Après l'écoute du test : décision script v2 (volume, couverture
   ڨ/emphatiques) avant tout gros enregistrement.
