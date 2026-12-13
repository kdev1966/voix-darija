# Voix darija pour Alrawi — script d'enregistrement test

Préparé le 12 décembre 2026, après ta décision d'entraîner ta propre voix darija.
Objectif : un premier test de 15 à 20 minutes de lecture, pour vérifier la chaîne
complète (enregistrement → alignement → entraînement → modèle ONNX local dans
embedkit) avant d'investir des heures. Rien n'est lancé : c'est un brouillon à
corriger par toi, qui parles la darija — moi je l'écris comme je la comprends.

## Règle d'or avant d'enregistrer

Lis chaque phrase **comme tu parles vraiment**. Si une phrase sonne faux dans ta
bouche, corrige-la dans ce fichier AVANT de l'enregistrer, jamais pendant :
le texte final doit correspondre exactement à ce que tu prononces, mot pour mot.
C'est ce couple texte/audio qui entraîne le modèle.

La colonne « arabizi » n'est pas à lire : elle sert plus tard à fixer la
prononciation (phonèmes) sans ambiguïté, parce que l'écriture arabe ne note
pas toutes les voyelles de la darija.

## Protocole d'enregistrement

- Pièce calme, porte fermée, pas de ventilateur ni de rue. Le bruit de fond
  s'apprend aussi, et il ressort dans chaque bulle.
- Même micro, même distance (une main environ), même position pour toutes
  les phrases. Ton Redmi Note 8 en mode avion fait l'affaire pour le test ;
  un micro-casque filaire est encore mieux si tu en as un.
- Format : WAV mono, 22 050 ou 24 000 Hz (24 kHz = celui de tiny-voca).
  Évite le MP3 et les « améliorations » automatiques.
- Une phrase par fichier si possible : `darija_001.wav`, `darija_002.wav`…
  Sinon un seul fichier avec 2 secondes de silence entre les phrases,
  on découpera après.
- Voix naturelle, rythme de conversation, pas de voix de présentateur.
  Les phrases marquées (?) montent en fin de question, celles marquées (!)
  ont de l'énergie — mais sans crier ni jouer un personnage.
- Si tu trébuches : silence, puis relis la phrase entière. On gardera la
  bonne prise, le texte doit rester exact.
- Sessions de 10 minutes maximum, avec de l'eau à côté. Une voix fatiguée
  s'entend dans le modèle.

## Les phrases

### Salutations et dialogue du quotidien

| # | Darija | Arabizi |
|---|---|---|
| 1 | صباح الخير، كيفاش أصبحت اليوم؟ | sbe7 el khir, kifech asba7t el youm? |
| 2 | مساء الخير، مرحبا بيك عندنا. | mse el khir, mar7ba bik 3andna. |
| 3 | لباس؟ الحمد لله، كل شي بخير. | labes? el 7amdullah, kol chay bkhir. |
| 4 | شنوّة أخبارك؟ عندي برشا ما شفتكش. | chnouwa a5barek? 3andi barcha ma choftekch. |
| 5 | يعيّشك، بارك الله فيك. | y3aychek, barek allah fik. |
| 6 | سامحني، تأخّرت شوية على الموعد. | sama7ni, t2a55art chwiya 3la el maw3ed. |
| 7 | ما يسالش، خذ وقتك. | ma ysalch, khoudh wa9tek. |
| 8 | بالله، تنجّم تعاوني في الحكاية هاذي؟ | billahi, tnajjem t3awenni fi el 7keya hedhi? |
| 9 | أي، بالطبع، قولّي شنوّة تحب. | ey, bettab3, 9olli chnouwa t7ebb. |
| 10 | استنّى لحظة، توّا نرجعلك. | estanna la7dha, tawwa narja3lek. |
| 11 | هيّا نمشيو، الوقت يجري. | hayya nemchiw, el wa9t yejri. |
| 12 | بشوية عليك، ما فمّا حتى مشكلة. | bchwiya 3lik, ma famma 7atta mochkla. |
| 13 | راني تعبت اليوم، نحب نرتاح. | rani t3ebt el youm, n7ebb nerta7. |
| 14 | غدوة نكملو، إن شاء الله. | ghodwa nkamlou, inchaallah. |
| 15 | تصبح على خير، نوم هاني. | tosba7 3la khir, noum hani. |

### Questions

| # | Darija | Arabizi |
|---|---|---|
| 16 | وين ماشي في الوقت هذا؟ | win mechi fi el wa9t hedha? |
| 17 | وقتاش ترجع للدار؟ | wa9tech tarja3 led-dar? |
| 18 | علاش ما جاوبتنيش على التليفون؟ | 3lech ma jewabtnich 3la et-telefoun? |
| 19 | كيفاش نوصلو لغادي من هنا؟ | kifech nouslou leghadi men hna? |
| 20 | شنوّة هذا؟ ما فهمت شي. | chnouwa hedha? ma fhamt chay. |
| 21 | شكون قالك الحكاية هاذي؟ | chkoun 9allek el 7keya hedhi? |
| 22 | قدّاش يلزم من الوقت باش نكملو؟ | 9addech yelzem men el wa9t bech nkamlou? |
| 23 | تحب قهوة ولا تاي؟ | t7ebb 9ahwa wella tey? |
| 24 | بالحقّ تحكي؟ ما نصدّقش! | bel7a99 ta7ki? ma nsadda9ch! |
| 25 | فمّا بلاصة فارغة ولا نستنّاو؟ | famma blasa fargha wella nestannaw? |

### Émotions et réactions (le cœur des bulles de BD)

| # | Darija | Arabizi |
|---|---|---|
| 26 | يا سلام! هذا هو اللي كنت نستنّى فيه. | ya slem! hedha houwa elli kont nestanna fih. |
| 27 | آه، توّا فهمت عليك. | ah, tawwa fhamt 3lik. |
| 28 | لا لا، مستحيل نعمل هكّا. | le le, mosta7il na3mel hakka. |
| 29 | راني فرحان برشا بالنتيجة. | rani far7an barcha ben-natija. |
| 30 | خفت شوية في الأول، أما لباس. | khoft chwiya fi el awwel, ama labes. |
| 31 | عيّيت من الحكاية هاذي. | 3ayyit men el 7keya hedhi. |
| 32 | بالله عليك، ركّز معايا لحظة. | billahi 3lik, rakkez m3aya la7dha. |
| 33 | هذي فكرة باهية، عجبتني برشا. | hedhi fekra behya, 3ajbetni barcha. |
| 34 | ما عادش نجم، يلزمني نرتاح. | ma 3adech najjem, yelzemni nerta7. |
| 35 | واو، شوف المنظر هذا! | waw, chouf el mandhar hedha! |
| 36 | حشمت على روحي، سامحني. | 7chamt 3la rou7i, sama7ni. |
| 37 | راني متأكد، جرّبتها بنفسي. | rani meta2akked, jarrabtha bnafsi. |
| 38 | شكّيت في روحي في الأول. | chakkkit fi rou7i fi el awwel. |
| 39 | الحمد لله، تعدّات على خير. | el 7amdullah, t3addet 3la khir. |
| 40 | يا خسارة، ضيّعنا الفرصة. | ya 5sara, dhayya3na el forsa. |

### Chiffres, temps, argent

| # | Darija | Arabizi |
|---|---|---|
| 41 | عندي اجتماع الساعة التسعة متاع الصباح. | 3andi ejtima3 es-se3a et-tes3a mte3 es-sbe7. |
| 42 | بقاو خمسة دقايق برك. | b9aw khamsa d9aya9 bark. |
| 43 | الثمن ثلاثين دينار، لا أكثر لا أقل. | eth-thaman thlethin dinar, le akther le a9all. |
| 44 | شريتها بمية وخمسين دينار. | chrit-ha b-miya w khamsin dinar. |
| 45 | اليوم الإثنين، وغدوة الثلاثاء. | el youm el ethnin, w ghodwa eth-thletha. |
| 46 | نخدم من الثمنية للخمسة. | nekhdem men eth-thmanya lel-khamsa. |
| 47 | عمري ما ننسى النهار هذاكا. | 3omri ma nensa en-nhar hedheka. |
| 48 | عندك صرف متاع عشرين دينار؟ | 3andek sarf mte3 3echrin dinar? |
| 49 | الكيلو بزوز دينارات ونص. | el kilou b-zouz dinarat w noss. |
| 50 | ألف مبروك، تستاهل كل خير. | alf mabrouk, testahel kol khir. |

### Maison, famille, nourriture

| # | Darija | Arabizi |
|---|---|---|
| 51 | الكسكسي متاع أمي ما كيفو حتى كسكسي. | el kosksi mte3 ommi ma kifou 7atta kosksi. |
| 52 | نحب بريك بالعظمة والتن. | n7ebb brik bel-3adhma wet-ton. |
| 53 | القهوة العربي ريحتها تفيّق الحومة. | el 9ahwa el 3arbi ri7etha tfayya9 el 7ouma. |
| 54 | الصغار يلعبو في الحومة حتى للمغرب. | es-sghar yal3abou fi el 7ouma 7atta lel-maghreb. |
| 55 | بابا يقوم بكري ويمشي للسوق. | baba y9oum bekri w yemchi les-sou9. |
| 56 | الدار نظيفة والجو هادي. | ed-dar ndhifa wel-jaw hedi. |
| 57 | جيب معاك الخبز وانت راجع. | jib m3ak el khobz wenti raja3. |
| 58 | الماكلة حارة شوية، أما بنينة. | el mekla 7arra chwiya, ama bnina. |
| 59 | الشتا جات والمطر تصبّ. | ech-chte jet wel-mtar tsobb. |
| 60 | الصيف في تونس سخون برشا. | es-sif fi tounes skhoun barcha. |

### Travail, ordinateur, projets (ton vocabulaire de développeur)

| # | Darija | Arabizi |
|---|---|---|
| 61 | الكود يخدم، أما يلزمو تنظيف. | el code yekhdem, ama yelzmou tandhif. |
| 62 | فمّا خطأ صغير في البرنامج. | famma khata2 sghir fi el barnemej. |
| 63 | جرّبت التطبيق على تليفوني وخدم. | jarrabt et-tatbi9 3la telefouni w khdam. |
| 64 | كل شي يخدم في الجهاز، بلا إنترنت. | kol chay yekhdem fi el jihez, ble internet. |
| 65 | النموذج صغير ويركب في التليفون. | en-namoudhaj sghir w yerkeb fi et-telefoun. |
| 66 | حفظت الخدمة، تنجّم تسكّر. | 7fadht el khedma, tnajjem tsakker. |
| 67 | الشاشة تجمّدت، يلزمني نعاود نشغّل. | ech-checha tjammadt, yelzemni n3awed nchaghghel. |
| 68 | الصوت واضح والكلام مفهوم. | es-sawt wadha7 wel-klem mafhoum. |
| 69 | هذي أول مرة نجرّب الحكاية هاذي. | hedhi awwel marra njarreb el 7keya hedhi. |
| 70 | بشوية بشوية، المشروع يكبر. | bchwiya bchwiya, el machrou3 yekber. |

### Phrases de bande dessinée (style Alrawi)

| # | Darija | Arabizi |
|---|---|---|
| 71 | خمسة دقايق برك، وبعد نرقد. | khamsa d9aya9 bark, w ba3d nor9od. |
| 72 | آخر إصلاح، ونمشي نرتاح. | ekher isla7, w nemchi nerta7. |
| 73 | اليوم نرتاح، ما فمّا حتى خدمة. | el youm nerta7, ma famma 7atta khedma. |
| 74 | نقرة وحدة برك... يا ربي. | na9ra wa7da bark... ya rabbi. |
| 75 | شكون يفيّقني في نص الليل؟ | chkoun yfayya9ni fi noss el lil? |
| 76 | الفكرة جاتني وأنا راقد. | el fekra jetni wena ra9ed. |
| 77 | غدوة نبدا بكري، نوعدك. | ghodwa nebda bekri, naw3dek. |
| 78 | القهوة هي الحل، كي العادة. | el 9ahwa hiya el 7all, ki el 3ada. |
| 79 | ما تصدّقش روحك، راك تعبت. | ma tsadda9ch rou7ek, rak t3ebt. |
| 80 | النهاية قريبة، كمّل شوية. | en-nihaya 9riba, kammel chwiya. |

### Sons à couvrir (consonnes et voyelles de la darija)

Ces phrases existent pour leurs sons, pas pour leur sens. Lis-les lentement
et clairement, sans forcer.

| # | Darija | Arabizi |
|---|---|---|
| 81 | القمر طلع فوق الجبل. | el 9amar tla3 fou9 ej-jbal. |
| 82 | ڨالّي ڨعد هنا واستنّى. | galli g3od hna westanna. |
| 83 | عيني وجعتني من الشاشة. | 3ini waj3etni men ech-checha. |
| 84 | الحوت في البحر والخضرة في السوق. | el 7out fi el b7ar wel-khodhra fi es-sou9. |
| 85 | الظل تحت الشجرة بارد. | edh-dhell ta7t ech-chajra bared. |
| 86 | الطريق طويل والضباب كثيف. | et-tri9 twil wedh-dhabeb kthif. |
| 87 | الصابون والمنشفة في الحمام. | es-saboun wel-manchfa fi el 7ammem. |
| 88 | الثعلب ذكي والذئب خطير. | eth-tha3lab dhaki wedh-dhi2b khatir. |
| 89 | الغيمة غطّات الشمس. | el ghima ghattet ech-chams. |
| 90 | الزهرة حمرا والورقة خضرا. | ez-zahra 7amra wel-war9a khadhra. |
| 91 | الشمعة ضوات البيت الكل. | ech-cham3a dhawet el bit el kol. |
| 92 | الجار قبل الدار، كيما يقولو. | ej-jar 9bal ed-dar, kima y9oulou. |
| 93 | الخبز سخون والجبن ذاب. | el khobz skhoun wel-jbon dhab. |
| 94 | الفلفل حار والليمون قارص. | el felfel 7ar wel-limoun 9ares. |
| 95 | النجمة تلمع في السما. | en-najma telma3 fi es-sma. |
| 96 | الباب مسكّر والمفتاح ضاع. | el beb msakker wel-mefte7 dha3. |
| 97 | الكتاب فوق الطاولة. | el kteb fou9 et-tawla. |
| 98 | الراجل مشى والمرا جات. | er-rajel mcha wel-mra jet. |
| 99 | الزيت والزيتون من بلادنا. | ez-zit wez-zitoun men bledna. |
| 100 | الهوا نظيف والجو صافي. | el hwa ndhif wel-jaw safi. |

## Après l'enregistrement

1. Tu m'envoies les fichiers (ou un échantillon de 5 phrases d'abord, pour
   valider le son avant de tout enregistrer).
2. On construit le fichier de métadonnées : une ligne par phrase,
   `darija_001|النص بالضبط`, plus la colonne arabizi pour les phonèmes.
3. On décide ensemble de l'entraînement : GPU en ligne gratuit (sessions
   limitées, tes enregistrements partent temporairement) ou tout en local
   sur ton Mac (beaucoup plus lent). C'est la question restée ouverte
   hier soir — le script, lui, sert dans les deux cas.
4. Premier modèle test, écoute sur des phrases jamais enregistrées, puis
   décision : on continue vers 2–3 heures, ou on ajuste.

## Limites de ce brouillon

- 100 phrases courtes = un test, pas une voix finale. La qualité viendra
  du volume (2–3 heures) et de la régularité du son.
- Certaines tournures sont peut-être plus « écrites » que ta darija parlée :
  corrige-les, c'est prévu pour ça.
- La phonémisation darija (texte → sons) reste le vrai travail technique
  derrière : ce script la prépare avec la colonne arabizi, il ne la remplace pas.
