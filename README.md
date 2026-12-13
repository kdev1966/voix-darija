# Voix darija d'Othman pour Alrawi

Projet : entraîner la propre voix d'Othman en darija tunisienne, pour remplacer la voix fusha de tiny-voca dans Alrawi. Le modèle final tournera en local, hors ligne, dans embedkit.

## Décision (2026-12-13)

Option 3, le chemin du milieu :
1. Tout préparer en local : script, enregistrement, jeu de données, phonèmes darija.
2. Valider la chaîne avec un mini-test.
3. Entraînement complet unique sur le compte Kaggle gratuit d'Othman (enregistrements envoyés temporairement, avec son accord).
4. Modèle final exporté en ONNX, intégré dans embedkit, testé dans Alrawi.

## Structure du dossier

```
voix-darija/
  script/          script d'enregistrement (100 phrases test)
  enregistrements/ fichiers originaux, session par session
  dataset/         jeu de données préparé
  kaggle/          notebook d'entraînement
  modele/          modèle final ONNX
```

Les originaux restent sur le MacBook d'Othman. Muse travaille sur des copies et renvoie les fichiers à chaque étape importante.

## État

- 2026-12-13 : échantillon test de 5 phrases reçu (darija.m4a), qualité validée pour l'entraînement : bruit de fond très bas (~-48 dB), voix claire, légère saturation sur quelques crêtes — s'éloigner un peu du micro pour les sessions.
- Prochain pas : enregistrer les 100 phrases du script par sessions de 10 minutes maximum (session-01.m4a, session-02.m4a...), silences de 1 à 2 s entre phrases, relire entièrement une phrase après un trébuchement. Envoyer chaque session à Muse pour vérification avant la suivante.
