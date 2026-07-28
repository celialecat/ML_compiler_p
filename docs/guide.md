# Guide : comprendre les compilateurs, le ML et ce projet

Ce document s'adresse a quelqu'un qui n'a jamais entendu parler de compilateurs. Il explique, pas a pas, ce qu'est un compilateur, pourquoi on veut l'ameliorer avec du machine learning, comment fonctionne ce projet, et comment lire ses resultats de tests.

---

## Table des matieres

1. [Qu'est-ce qu'un compilateur ?](#1-quest-ce-quun-compilateur-)
2. [Comment fonctionne un compilateur ?](#2-comment-fonctionne-un-compilateur-)
3. [Le probleme : les decisions d'optimisation](#3-le-probleme--les-decisions-doptimisation)
4. [Pourquoi utiliser le machine learning ?](#4-pourquoi-utiliser-le-machine-learning-)
5. [JEPA-COMPILER : comment un reseau de neurones "comprend" le code](#5-jepa-compiler--comment-un-reseau-de-neurones-comprend-le-code)
6. [Ce que ce projet ameliore par rapport a JEPA](#6-ce-que-ce-projet-ameliore-par-rapport-a-jepa)
7. [Comment fonctionne ce projet](#7-comment-fonctionne-ce-projet)
8. [En quoi c'est different des autres approches](#8-en-quoi-cest-different-des-autres-approches)
9. [Les tests et comment lire les resultats](#9-les-tests-et-comment-lire-les-resultats)
10. [Glossaire](#10-glossaire)

---

## 1. Qu'est-ce qu'un compilateur ?

Quand on ecrit un programme informatique, on l'ecrit dans un **langage de programmation** comprehensible par un humain (C, Python, Java...). Mais l'ordinateur ne comprend pas directement ce langage. Il ne comprend que des suites de 0 et de 1 -- le **code machine**.

Un **compilateur** est un programme qui traduit le code ecrit par un humain en code machine executable par l'ordinateur.

```
Code source (lisible par un humain)
        |
        v
   [COMPILATEUR]
        |
        v
Code machine (executable par l'ordinateur)
```

**Analogie** : un compilateur, c'est comme un traducteur qui traduit un livre du francais vers le chinois. Le livre reste le meme (meme histoire, memes idees), mais il est ecrit dans une langue differente. Le compilateur fait pareil : il traduit un programme ecrit en C vers le "langage" de l'ordinateur, sans changer ce que le programme fait.

### Exemples concrets

Quand on ecrit en C :

```c
int ajouter(int a, int b) {
    return a + b;
}
```

Le compilateur transforme ca en instructions machine comme :

```
ADD R0, R1, R2    (additionner les registres R1 et R2, mettre le resultat dans R0)
RET               (retourner le resultat)
```

Les compilateurs les plus utilises aujourd'hui sont **GCC** et **Clang/LLVM** (tous deux gratuits et open source).

---

## 2. Comment fonctionne un compilateur ?

Un compilateur ne fait pas la traduction d'un seul coup. Il procede en plusieurs etapes :

```
Code source (C, C++, Rust...)
        |
        v
  1. ANALYSE       -- Comprend la structure du code
        |
        v
  2. REPRESENTATION -- Traduit en langage intermediaire (IR)
   INTERMEDIAIRE
        |
        v
  3. OPTIMISATION   -- Ameliore le code sans changer ce qu'il fait
        |
        v
  4. GENERATION     -- Traduit en code machine final
     DE CODE
```

### Etape 1 : Analyse

Le compilateur lit le code source et verifie qu'il est correct syntaxiquement (comme un correcteur orthographique).

### Etape 2 : Representation intermediaire (IR)

Le compilateur traduit le code en un **langage intermediaire** (IR) -- une forme interne simplifiee qui n'est ni du code source ni du code machine, mais quelque chose entre les deux. C'est comme une "version de travail" du programme.

L'IR de LLVM ressemble a ca :

```llvm
define i32 @ajouter(i32 %a, i32 %b) {
  %resultat = add i32 %a, %b
  ret i32 %resultat
}
```

Pourquoi cette etape ? Parce qu'en travaillant sur l'IR, le compilateur peut optimiser le code de la meme maniere, quel que soit le langage source (C, C++, Rust) ou la machine cible (Intel, ARM, etc.).

### Etape 3 : Optimisation

C'est l'etape la plus importante pour nous. Le compilateur applique des dizaines de **passes d'optimisation** -- des transformations qui ameliorent le code :

| Optimisation | Ce qu'elle fait | Exemple |
|---|---|---|
| **Elimination de code mort** | Supprime le code qui ne sert a rien | `x = 5; x = 10;` -> la premiere ligne est inutile |
| **Propagation de constantes** | Remplace les variables par leur valeur connue | `x = 3; y = x + 1;` -> `y = 4;` |
| **Simplification algebrique** | Simplifie les calculs | `a * 2` -> `a + a` (ou `a << 1`, un decalage binaire) |
| **Inlining** | Copie le corps d'une petite fonction a l'endroit de l'appel | Evite le cout d'un appel de fonction |
| **Deroulage de boucles** | Repete le corps de la boucle plusieurs fois | Reduit le nombre de comparaisons et sauts |

Ces optimisations ne changent **jamais** ce que le programme fait (les resultats sont identiques). Elles changent seulement **comment** il le fait, pour qu'il aille plus vite ou utilise moins de memoire.

### Etape 4 : Generation de code

Le compilateur traduit l'IR optimise en code machine specifique a l'ordinateur cible (x86 pour Intel/AMD, ARM pour telephones, etc.).

---

## 3. Le probleme : les decisions d'optimisation

Appliquer les optimisations n'est pas simple. Le compilateur doit prendre des **centaines de decisions** :

- Faut-il inliner cette fonction ? (si elle est petite, oui ; si elle est grosse, ca risque de ralentir en occupant trop de place dans le cache du processeur)
- Faut-il derouler cette boucle ? Si oui, combien de fois ?
- Dans quel **ordre** appliquer les passes ? (l'ordre compte : si on inline d'abord, la propagation de constantes pourra peut-etre simplifier plus de choses ensuite)

Aujourd'hui, ces decisions sont prises par des **regles ecrites a la main** (des heuristiques) :

```
SI la fonction fait moins de 100 instructions :
    on l'inline
SINON :
    on ne l'inline pas
```

Le probleme de ces regles :

1. **Elles sont figees.** Le seuil de 100 est un compromis "moyen" -- il marche bien en general mais pas pour votre programme specifique.
2. **Elles ne voient pas les interactions.** Inliner la fonction A pourrait rendre la boucle B optimisable, mais la regle de l'inlining ne le sait pas.
3. **Elles sont impossibles a maintenir.** Avec des dizaines de processeurs differents (Intel, AMD, ARM, GPU...), il faudrait des regles differentes pour chaque cible.

---

## 4. Pourquoi utiliser le machine learning ?

L'idee est de **remplacer ces regles ecrites a la main par des modeles entraines** sur des millions de programmes. Un modele de ML peut :

- **Voir le programme dans sa globalite** (pas juste la fonction qu'on est en train d'optimiser)
- **S'adapter** au programme specifique (au lieu d'appliquer un seuil fixe)
- **Apprendre des patterns complexes** que les humains n'auraient pas formules

### Analogie

Imaginez qu'un chef cuisinier doive assaisonner un plat. L'approche "heuristique" serait :

> "Toujours mettre 5g de sel par litre."

L'approche ML serait :

> "Gouter le plat, analyser les ingredients, et ajuster l'assaisonnement en fonction de ce plat precis."

### Ce que le ML peut ameliorer dans un compilateur

| Decision | Heuristique actuelle | Avec ML |
|---|---|---|
| **Inlining** | Seuil de taille fixe (100 instructions) | Predire le gain reel pour ce contexte precis |
| **Ordre des passes** | Ordre fixe code en dur | Chercher le meilleur ordre pour ce programme |
| **Deroulage de boucles** | Facteur fixe (4x) | Predire le facteur optimal selon la taille des donnees et le cache |
| **Vectorisation** | Regles sur la forme des boucles | Detecter des patterns non evidents |

### Pourquoi c'est economiquement important

Si un compilateur ML produit du code **5% plus rapide** :

- Pour un data center qui depense 1 milliard en serveurs, c'est **50 millions d'economies** par an
- Moins de serveurs = moins d'electricite = moins d'emissions de CO2
- Pour un telephone, c'est une meilleure autonomie de batterie

Des entreprises comme Google (avec MLGO) et Meta travaillent deja sur ces approches.

---

## 5. JEPA-COMPILER : comment un reseau de neurones "comprend" le code

Avant de pouvoir optimiser le code avec du ML, il faut d'abord que la machine **comprenne** le code. C'est le probleme que resout JEPA-COMPILER (https://github.com/samirobbinsss/JEPA-COMPILER) : apprendre a **representer** un programme sous forme de vecteur numerique.

### Transformer le code en graphe

Un humain lit le code ligne par ligne. Un reseau de neurones ne peut pas faire ca directement. Il lui faut une representation structuree. JEPA-COMPILER utilise **ProgramML**, qui transforme le code en un **graphe** (un reseau de noeuds et de liens) avec trois types de connexions :

```
                    Programme C
                        |
                        v
              clang -O{0,1,2,3}
                        |
                        v
                    LLVM IR
                        |
                        v
               Graphe ProgramML
               /       |       \
              /        |        \
    Controle       Donnees      Appels
   (quel bloc      (quelle     (quelle
   s'execute       variable    fonction
   apres quel)     est lue/    appelle
                   ecrite ou)  quelle)
```

**Analogie** : imaginez une carte d'une ville.
- Les **noeuds** sont les batiments (chaque instruction du programme est un batiment)
- Les **liens de controle** sont les routes (dans quel ordre on visite les batiments)
- Les **liens de donnees** sont les tuyaux d'eau (quelle donnee circule entre les batiments)
- Les **liens d'appel** sont les lignes de telephone (quel batiment appelle quel autre)

Chaque noeud porte une etiquette : son **opcode** (le type d'operation -- `add` pour une addition, `br` pour un branchement, `ret` pour un retour de fonction, etc.).

### Le reseau de neurones : un GNN a 6 couches

Un **GNN** (Graph Neural Network) est un reseau de neurones specialise pour les graphes. Il fonctionne par **passage de messages** : chaque noeud "parle" a ses voisins, et apres plusieurs tours de conversation, chaque noeud a absorbe de l'information sur son contexte.

```
Architecture du GNN de JEPA-COMPILER :

   Noeud "add"             Noeud "mul"
       |                       |
       v                       v
  [Embedding]             [Embedding]
  (transforme le          (transforme le
   mot en vecteur)          mot en vecteur)
       |                       |
       v                       v
  [+ Position]            [+ Position]
  (ajoute l'info          (degre entrant/
   de structure)           sortant par type
       |                   de lien)
       v                       |
       +------- Couche 1 ------+  <-- passage de messages (3 types de liens)
       +------- Couche 2 ------+  <-- chaque couche voit plus loin dans le graphe
       +------- Couche 3 ------+
       +------- Couche 4 ------+
       +------- Couche 5 ------+
       +------- Couche 6 ------+
       |                       |
       v                       v
  [Pooling : mean + max]       |
  (resumer tous les noeuds     |
   en un seul vecteur)         |
       |
       v
  Vecteur de 512 dimensions
       |
       v
  +----+----+
  |         |
  v         v
Tete 1    Tete 2
(z_sem)   (z_speed)
96 dim    32 dim
```

**Concretement** :
1. Chaque noeud commence comme un identifiant (ex: "add" = token #42)
2. L'**embedding** transforme cet identifiant en un vecteur de 128 nombres
3. L'**encodage de position** (StructuralPE) ajoute de l'information sur la structure locale : combien de liens de chaque type arrivent et partent de ce noeud (log du degre entrant/sortant pour controle, donnees et appels)
4. Les **6 couches GraphConv** font passer des messages entre voisins -- apres 6 tours, un noeud a de l'information sur des noeuds jusqu'a 6 liens de distance
5. Le **pooling** (mean + max) combine tous les noeuds en un seul vecteur de 512 dimensions qui resume l'ensemble du programme
6. Deux **tetes de projection** (petits MLP) separent ce vecteur en `z_sem` (96 dim) et `z_speed` (32 dim)

### La factorisation : semantique vs performance

L'idee centrale de JEPA-COMPILER est de **decouper** la representation en deux blocs independants :

```
z = [    z_sem (96 dim)    |  z_speed (32 dim)  ]
     ce que le code FAIT      comment il est OPTIMISE
```

| Bloc | Ce qu'il capture | Reste identique quand... | Change quand... |
|---|---|---|---|
| **z_sem** | La *semantique* (ce que le programme calcule) | On optimise le meme programme (-O0 -> -O3) | On change le programme |
| **z_speed** | Le *profil d'optimisation* (a quel point le code est optimise) | On change de programme | On change le niveau d'optimisation |

**Analogie** : imaginez qu'on decrive un livre avec deux notes :
- **Note de contenu** (z_sem) : "c'est un roman policier avec un detective a Paris" -- cette note ne change pas si on traduit le livre en anglais
- **Note de style** (z_speed) : "ecrit dans un style concis, phrases courtes" -- cette note serait la meme pour n'importe quel livre ecrit dans ce style

Le defi est de forcer ces deux blocs a etre **independants** : z_sem ne doit contenir aucune information sur l'optimisation, et z_speed ne doit contenir aucune information sur le programme.

### Comment l'entrainement fonctionne : VICReg et les forces de la loss

L'entrainement est **100% auto-supervise** (pas de labels humains). Le signal vient de la structure naturelle des donnees : un meme programme compile a 4 niveaux differents (-O0, -O1, -O2, -O3).

La fonction de perte (loss) combine **trois forces** independantes. C'est un equilibre subtil, comme un systeme de ressorts :

```
              FORCE 1 : ATTRACTION (regrouper)
              Rapprocher les vues du meme groupe

              Meme programme, differents -O :
              O0 ------>  centroide  <------ O3
              O1 ------>     *       <------ O2
                    z_sem se regroupe par programme

              Meme -O, differents programmes :
              prog_A ---->  centroide  <---- prog_C
              prog_B ---->     *       <---- prog_D
                    z_speed se regroupe par niveau -O


              FORCE 2 : ANTI-EFFONDREMENT (VICReg)
              Empecher le reseau de tricher

              Sans cette force, le reseau pourrait
              mettre tout le monde au meme point
              (z_sem = [0,0,...,0] pour tout le monde
              -> la loss d'attraction serait 0, mais
              l'information serait perdue)

              VICReg empeche ca avec deux mecanismes :

              a) Variance : chaque dimension DOIT varier
                 dim 1 : [0.3, -1.2, 0.8, ...] OK (std >= 1)
                 dim 2 : [0.0, 0.0, 0.0, ...]  PENALISE

              b) Covariance : les dimensions doivent
                 etre INDEPENDANTES (decorrelees)
                 Si dim1 et dim2 bougent toujours ensemble,
                 elles sont redondantes -> penalise


              FORCE 3 : DECORRELATION CROISEE (eloignement)
              Forcer z_sem et z_speed a porter des infos DIFFERENTES

              z_sem dim 1 -----X----- z_speed dim 1
              z_sem dim 2 -----X----- z_speed dim 2
              z_sem dim 3 -----X----- z_speed dim 3

              La cross-covariance entre z_sem et z_speed
              doit etre nulle : aucune dimension de z_sem
              ne doit etre correlee avec une dimension de z_speed
```

**La formule complete** :
```
L = sem_weight * L_sem + speed_weight * L_speed + cross_weight * L_cross

ou chaque L_bloc = sim * attraction_vers_centroide
                 + std * hinge_variance
                 + cov * decorrelation_intra_bloc
```

Les coefficients par defaut sont `sim=25, std=25, cov=1` (issus du papier VICReg de Bardes, Ponce et LeCun, 2022).

### Le bug de normalisation : pourquoi c'est important

Une histoire instructive : la premiere version de JEPA-COMPILER produisait des embeddings qui n'utilisaient que **3 dimensions sur 96** (rang effectif de z_sem = 2.97). Tout semblait effondre.

La cause ? Un bug subtil de **normalisation** dans la loss :

```python
# BUG : l'attraction SOMMAIT sur les dimensions (facteur D = 96)
return ((z - centroids[group]) ** 2).sum(dim=1).mean()
#                                    ^^^^^
# -> force effective d'attraction = 25 * 96 = 2400

# CORRECTION : l'attraction fait la MOYENNE sur les dimensions
return ((z - centroids[group]) ** 2).mean()
#                                    ^^^^^
# -> force effective d'attraction = 25 (comme prevu)
```

Le probleme : l'attraction (force 1) etait **96 fois trop forte** par rapport a l'anti-effondrement (force 2). Le reseau faisait ce qu'on lui demandait -- minimiser l'attraction -- mais en ecrasant tout sur 3 dimensions, il rendait l'anti-effondrement impuissant.

Apres correction (memes donnees, memes coefficients, juste la normalisation) :

| | Avant correction | Apres correction |
|---|---|---|
| **Rang effectif de z_sem** (sur 96) | **2.97** | **72.4** |
| Dimensions pour 90% de variance | 2 | 48 |
| Gap cosinus z_sem | 0.77 | 0.90 |

Lecon : en ML, les **details d'implementation comptent autant que l'architecture**. Un facteur multiplicatif oublie peut ruiner l'entrainement.

### Resultats de JEPA-COMPILER

Apres correction, sur 400 programmes de test (ExeBench), l'encodeur produit un disentanglement propre :

| Bloc | Metrique | Valeur | Interpretation |
|---|---|---|---|
| **z_sem** | Gap cosinus | **0.89** | z_sem identifie tres bien le programme |
| **z_sem** | Silhouette par -O | **-0.004** | z_sem ignore le niveau d'optimisation |
| **z_sem** | Rang effectif (sur 96) | **72.4** | Utilise bien ses 96 dimensions |
| **z_speed** | Gap cosinus | **0.52** | z_speed separe les niveaux d'optimisation |
| **z_speed** | Silhouette par programme | **-0.91** | z_speed ignore le programme |

La factorisation fonctionne, mais z_speed ne distingue que **O0 vs {O1, O2, O3}** (un seul axe, ~1 bit d'information). C'est une limitation des donnees (clang produit un IR quasi identique pour O1/O2/O3 sur des fonctions isolees), pas du modele.

---

## 6. Ce que ce projet ameliore par rapport a JEPA

JEPA-COMPILER est un **encodeur** : il represente le code, mais ne l'optimise pas. Notre projet prend les idees de JEPA et les complete avec les pieces manquantes.

### Le probleme de JEPA : pas de repulsion entre groupes

Un probleme identifie dans JEPA-COMPILER (finding #4 du `loss_review.md`) est que la loss ne fait que **rapprocher** les vues d'un meme groupe vers leur centroide. Il n'y a aucune force explicite qui **eloigne** les groupes les uns des autres.

```
Ce que fait JEPA (attraction seulement) :

  Groupe A              Groupe B
  o   o                 o   o
   \ /                   \ /
    * (centroide A)       * (centroide B)

  Les points convergent vers leur centroide,
  mais rien n'empeche les deux centroides
  de se superposer !


Ce qu'il FAUDRAIT (attraction + repulsion) :

  Groupe A    <------>    Groupe B
  o   o      repulsion    o   o
   \ /       explicite      \ /
    *                        *

  Les centroides sont pousses a s'eloigner
  les uns des autres -> meilleure separation
```

Toute la separation entre groupes dans JEPA depend du terme de **covariance** de VICReg, qui est un mecanisme indirect. C'est comme si on esperait que des gens se dispersent dans une piece sans jamais leur dire de s'eloigner les uns des autres -- ca marche partiellement, mais pas de maniere optimale.

Notre projet corrige ce probleme de deux manieres :

1. **Verification formelle** : au lieu de se fier uniquement a la representation apprise, on **prouve mathematiquement** que les optimisations preservent la semantique. Meme si z_sem echoue a detecter un changement, Z3 le trouvera.

2. **Tests differentiels** : la deuxieme couche de verification, par execution concrete, attrape ce que ni z_sem ni Z3 n'auraient vu.

### Les 7 ameliorations cles

```
JEPA-COMPILER (encodeur seul)              Ce projet (pipeline complet)
================================           ================================

1. Encodeur GNN -> z_sem, z_speed     ---> Encodeur IR features (14D)
   (represente le code)                     + cost model (predit si optimise)

2. Pas d'optimiseur                   ---> Proposeur de passes (O1-O3,
   (le thermometre sans le moteur)          random, hill-climbing)

3. Pas de verification                ---> Z3 Translation Validation
   (on fait confiance au modele)            (preuve mathematique)

4. Pas de tests                       ---> YARPGen differential testing
   (on espere que c'est correct)            (execution concrete)

5. Attraction seulement               ---> Propose-then-verify :
   (pas de repulsion explicite)             le verificateur REJETTE
                                            les mauvaises optimisations

6. Signal z_speed limite               ---> Sequences de passes reelles
   (~1 bit : O0 vs optimise)                appliquees a l'IR

7. Pas de boucle fermee               ---> Boucle complete :
   (encodeur isole)                         proposer -> verifier -> accepter
                                            -> mesurer -> recommencer
```

### Ce que JEPA apporte a ce projet

Ce projet n'est pas un remplacement de JEPA -- il s'en inspire et le complete :

- **L'idee de factorisation** (z_sem vs z_speed) est la fondation conceptuelle : separer ce que le code fait de comment il est optimise
- **L'architecture GNN sur ProgramML** montre comment representer le code comme un graphe
- **VICReg** montre comment entrainer sans labels tout en evitant l'effondrement
- **Le bug de normalisation** est une lecon cruciale sur l'importance des details d'implementation
- **Le gate O2 ~= O3** montre qu'il faut des programmes entiers (pas juste des fonctions isolees) pour distinguer les niveaux d'optimisation avances

---

## 7. Comment fonctionne ce projet

Ce projet implemente un **optimiseur de compilateur avec verification formelle**. Voici comment il fonctionne, etape par etape.

> Les figures ci-dessous sont generees par `scripts/generate_figures.py` a partir des vraies donnees de test du projet. Executez `python scripts/generate_figures.py` pour les regenerer.

### Architecture generale

```
Programme C (ecrit par un humain)
        |
        v
  clang -O0          (compilation sans optimisation)
        |
        v
  IR de reference     (le programme sous forme intermediaire, non optimise)
        |
        v
  [PROPOSEUR]         (propose des sequences d'optimisation)
  |   |   |
  v   v   v
  Sequence 1   Sequence 2   Sequence 3 ...
  (instcombine, (mem2reg,     (gvn, sccp,
   simplifycfg)  inline, dce)  licm, dce)
        |
        v
  [VERIFICATEUR]      (verifie que chaque optimisation est CORRECTE)
        |
       / \
      /   \
     v     v
  ACCEPTER  REJETER
  (correct)  (incorrecte, on garde le code original)
```

### Les trois composants principaux

#### 1. Le Proposeur (src/optimizer/)

Le proposeur genere des **sequences de passes d'optimisation** a tester. Il propose :

- Des sequences standard (equivalentes a `-O1`, `-O2`, `-O3` de clang)
- Des sequences aleatoires (combinaisons nouvelles de passes)
- Des sequences mutees (on prend la meilleure sequence trouvee et on la modifie legerement)

C'est une approche de **recherche par escalade** (hill climbing) : on commence par une sequence aleatoire, on la mute, on garde la mutation si elle est meilleure, et on recommence.

#### Comment les optimisations transforment le code (IR)

Le graphique ci-dessous montre comment les metriques de l'IR changent a chaque niveau d'optimisation. On voit clairement que `-O1` reduit drastiquement le nombre d'instructions et d'allocations memoire par rapport a `-O0`, et que `-O2`/`-O3` apportent des reductions supplementaires :

![IR Features par niveau d'optimisation](figures/ir_features_by_opt_level.png)

**Comment lire ce graphique :** chaque groupe de 4 barres represente un programme de test. Les barres bleues (`-O0`) sont toujours les plus hautes (code non optimise = plus d'instructions, plus d'allocations). Les barres vertes/orange/rouges montrent la reduction apportee par chaque niveau d'optimisation.

#### Reduction de la taille du code

![Reduction de taille IR](figures/ir_size_reduction.png)

**Comment lire ce graphique :** chaque barre represente le pourcentage d'instructions en moins par rapport a `-O0`. Par exemple, `bitwise` passe de 47 instructions (`-O0`) a 7 (`-O1`), soit une reduction de ~85%.

#### 2. Le Verificateur (src/verifier/)

C'est le coeur du projet. Avant d'accepter une optimisation, on **prouve** qu'elle est correcte avec deux methodes independantes :

**Methode 1 : Preuve mathematique (Z3 Translation Validation)**

On utilise un **solveur SMT** (Z3, developpe par Microsoft) pour prouver mathematiquement que le programme optimise calcule exactement la meme chose que le programme original.

Comment ca marche :
1. On traduit l'IR original en formule mathematique : `f(a) = a + 1`
2. On traduit l'IR optimise en formule mathematique : `g(a) = a + 1`
3. On demande a Z3 : "existe-t-il une valeur de `a` pour laquelle `f(a) != g(a)` ?"
4. Si Z3 repond "non, aucune valeur ne donne un resultat different", c'est **prouve** correct
5. Si Z3 trouve une valeur (un **contre-exemple**), l'optimisation est **incorrecte**

C'est une **vraie preuve mathematique**, pas juste un test. Si Z3 dit que c'est equivalent, c'est equivalent pour **toutes** les entrees possibles (meme les milliards de milliards qu'on n'aurait jamais testees).

**Methode 2 : Tests differentiels (YARPGen)**

On compile le programme original et le programme optimise, on les execute avec les memes entrees, et on verifie que les sorties sont identiques.

YARPGen est un outil (developpe par Intel) qui genere automatiquement des programmes C aleatoires **sans comportement indefini** -- c'est-a-dire des programmes dont le resultat est garanti identique quel que soit le compilateur.

```
Programme original (compile sans optimisation) --entrees--> sorties_ref
Programme optimise (compile avec nos passes)   --entrees--> sorties_test

sorties_ref == sorties_test ?  OUI -> OK   NON -> BUG !
```

#### 3. L'Encodeur (src/encoder/)

L'encodeur analyse la **structure** de l'IR (le code intermediaire) et la resume en un vecteur de 14 nombres :

- Nombre total d'instructions
- Nombre de blocs de base (sections de code sans branchement)
- Nombre d'allocations memoire
- Nombre de chargements/ecritures memoire
- Etc.

Ces nombres permettent de **predire** si un programme est optimise ou non, et de mesurer l'effet d'une optimisation.

### Le pipeline complet

Quand on lance la verification, voici ce qui se passe :

```
ETAPE 1 : Propose-then-Verify (proposer puis verifier)
  Pour chaque programme de test :
    Pour chaque sequence de passes :
      1. Compiler le programme sans optimisation -> IR de base
      2. Appliquer les passes d'optimisation -> IR optimise
      3. Verifier avec Z3 (preuve mathematique)
      4. Verifier avec tests differentiels (execution concrete)
      5. Si les deux methodes disent "correct" -> ACCEPTER
         Sinon -> REJETER

ETAPE 2 : Tests aleatoires YARPGen
  1. Generer 20 programmes C aleatoires
  2. Compiler chacun a -O0 (pas d'optimisation) et -O2 (optimise)
  3. Executer les deux versions
  4. Comparer les sorties -> doivent etre identiques

ETAPE 3 : Preuves formelles Z3
  Pour chaque programme :
    Comparer l'IR a differents niveaux d'optimisation
    Z3 essaie de prouver l'equivalence
```

---

## 8. En quoi c'est different des autres approches

### Les systemes existants

| Systeme | Qui l'a fait | Ce qu'il fait | Limite |
|---|---|---|---|
| **MLGO** | Google | Utilise le RL (apprentissage par renforcement) pour decider si on inline une fonction | Ne couvre que l'inlining et l'allocation de registres |
| **CompilerGym** | Meta | Un environnement pour entrainer des agents RL a optimiser | C'est un framework, pas un optimiseur |
| **LLM Compiler** | Meta | Un grand modele de langage entraine sur de l'assembleur | Boite noire, pas de verification formelle |
| **CompCert** | Inria (France) | Compilateur C dont la correction est prouvee mathematiquement en Coq | Extremement lent a developper (100 000 lignes de preuves), pas d'optimisation guidee par ML |
| **Alive2** | Universite d'Utah | Verifie que les optimisations de LLVM sont correctes | Outil de verification seulement, pas d'optimisation |

### Ce que ce projet apporte de nouveau

**1. Architecture "propose-then-verify" (proposer puis verifier)**

C'est la difference fondamentale. Les systemes ML existants (MLGO, LLM Compiler) font confiance au modele : si le modele dit "inline cette fonction", on l'inline sans verifier.

Notre approche est differente : le modele ML peut proposer **n'importe quoi** (meme des optimisations incorrectes), parce qu'on verifie chaque proposition avant de l'accepter. La securite ne depend pas du modele mais du **verificateur**.

```
Systemes classiques :
  Modele ML -> decision -> on l'applique (on fait confiance)

Notre approche :
  Modele ML -> proposition -> VERIFICATEUR -> accepter OU rejeter
                                  |
                         (garde-fou independant)
```

C'est plus sur : meme si le modele ML se trompe, le verificateur l'arretera.

**2. Double verification (ceinture ET bretelles)**

On ne se contente pas d'une seule methode de verification. On en combine deux :
- **Z3** : preuve mathematique (exhaustive mais limitee aux programmes simples)
- **Tests differentiels** : execution concrete (fonctionne sur tous les programmes mais ne teste qu'un nombre fini d'entrees)

Si les deux methodes sont d'accord, on a une confiance tres elevee. Si l'une dit "incorrect", on rejette.

**3. Recherche iterative guidee**

Au lieu de tester des sequences de passes au hasard, le projet utilise une recherche par **escalade** (hill climbing) :
1. Commencer avec une sequence aleatoire
2. La muter (ajouter/supprimer/modifier des passes)
3. Verifier la mutation
4. Si elle est meilleure, la garder comme nouvelle base
5. Recommencer

Ca permet de trouver des sequences d'optimisation que personne n'aurait ecrites a la main.

---

## 9. Les tests et comment lire les resultats

Quand on execute le pipeline de verification, on obtient trois series de resultats. Voici comment les interpreter.

### Vue d'ensemble des resultats

![Resultats de verification](figures/verification_results.png)

**Comment lire ce graphique :** trois panneaux, un par stage de verification. Le Stage 1 montre 49/49 pass sequences acceptees (aucune rejetee). Le Stage 2 montre 0 echecs sur 16 tests YARPGen (4 skipped = erreurs de linkage, pas des bugs). Le Stage 3 montre la repartition des preuves Z3 : 21 prouvees, 0 refutees, 14 inconnues.

Voici le detail de chaque stage :

### Stage 1 : Propose-then-Verify

```
Stage 1 (Propose-then-Verify): 49/49 accepted
```

**Ce que ca veut dire :**
- On a teste 7 programmes differents avec 7 sequences de passes chacun = 49 combinaisons
- **49/49 accepted** signifie que les 49 optimisations proposees ont ete verifiees correctes
- Pour chaque combinaison, on voit : `verify=z3-tv:True+diff-test:True` -- les deux methodes de verification (Z3 et tests differentiels) confirment la correction

**Que signifierait un echec ?**
- `REJECTED` signifierait que l'optimisation a change le comportement du programme -- c'est un bug dans la sequence de passes, pas dans notre outil (notre outil a **correctement detecte** le probleme)

### Stage 2 : YARPGen

```
Stage 2 (YARPGen): 16/20 passed, 0 failed, 4 skipped
```

**Ce que ca veut dire :**
- On a genere 20 programmes C aleatoires avec YARPGen
- **16 passed** : pour 16 programmes, la version optimisee produit exactement le meme resultat que la version non optimisee
- **0 failed** : **aucun** programme n'a produit un resultat different -- c'est le chiffre le plus important
- **4 skipped** : 4 programmes n'ont pas pu etre compiles a cause d'erreurs de linkage (fonctions mathematiques manquantes dans le code genere par YARPGen) -- ce n'est pas un bug de notre outil, c'est une limitation de YARPGen

**Que signifierait un echec ?**
- `FAILED` signifierait qu'un programme optimise produit un resultat different du programme original -- ce serait un **vrai bug** dans le compilateur. C'est exactement ce type de bug que Csmith (outil similaire a YARPGen) a trouve des centaines de fois dans GCC et LLVM.

### Stage 3 : Z3 Translation Validation

```
Stage 3 (Translation Valid.): 21 proved, 0 disproved, 14 unknown
```

**Ce que ca veut dire :**

- **21 proved** (prouve) : Z3 a mathematiquement prouve que l'IR optimise est equivalent a l'IR original. C'est une **preuve formelle** -- ca veut dire que pour **toutes les entrees possibles** (des milliards de milliards), les deux versions donneront toujours le meme resultat. C'est le niveau de garantie le plus fort qui existe en informatique.

- **0 disproved** (refute) : Z3 n'a trouve **aucun** contre-exemple. C'est le chiffre le plus important : s'il etait different de 0, ca signifierait qu'une optimisation a change le comportement du programme.

- **14 unknown** (inconnu) : Z3 n'a pas pu conclure. C'est normal et attendu. Voici pourquoi :

  Ces 14 cas sont tous des comparaisons entre des niveaux d'optimisation tres differents (par exemple `-O0` vs `-O2`). Quand clang optimise agressivement un programme, il restructure completement le code : il renomme les variables internes, reorganise les blocs, supprime des etapes intermediaires. Le code optimise est si different du code original que Z3 ne peut plus les comparer directement (les variables s'appellent `%22, %23` dans un cas et `%0, %1` dans l'autre -- Z3 ne sait pas que ce sont les memes).

  Notre outil detecte ce cas (il verifie que les ensembles de variables sont "disjoints") et retourne `UNKNOWN` au lieu de donner un faux resultat. C'est un comportement **correct et conservateur** : quand on ne peut pas prouver, on ne pretend pas.

  Quand les variables correspondent (meme passe d'optimisation appliquee manuellement), Z3 prouve systematiquement l'equivalence -- d'ou les 21 preuves.

### Les tests unitaires

```
Unit tests: 12/12 passed
```

12 tests automatises qui verifient le bon fonctionnement de chaque composant individuellement :

- `test_algebraic_equivalence` : verifie que Z3 prouve `a * 2 == a + a` (une identite mathematique)
- `test_different_computation_disproves` : verifie que Z3 **rejette** `a + 1 != a + 2` (deux calculs differents)
- `test_module_pass_wrapping` : verifie que les passes sont correctement formatees pour LLVM 17
- Etc.

### Le modele de cout : est-ce que l'optimisation est detectee ?

Le cost model predit si un programme est optimise ou non, a partir de ses features IR :

![Cost model scores](figures/cost_model_scores.png)

**Comment lire ce graphique :** les barres bleues (`-O0`) ont un score proche de 0 (= non optimise), les barres orange (`-O2`) ont un score au-dessus de 0.5 (= optimise). La ligne pointillee jaune est la frontiere de decision. Le modele detecte correctement l'optimisation pour 6/7 programmes (le 7eme, `nested_loops`, a un score O2 de 0.42 juste sous le seuil car il reste complexe meme apres optimisation).

### Visualisation de l'espace des features (PCA)

La figure ci-dessous projette les vecteurs de features IR (14 dimensions) en 2D par ACP (Analyse en Composantes Principales). C'est l'analogue de la figure de disentanglement z_sem/z_speed de JEPA-COMPILER :

![PCA disentanglement](figures/feature_pca_disentanglement.png)

**Comment lire ce graphique :**
- **A gauche** (colore par programme) : chaque programme forme un cluster distinct. Les 4 points d'un meme programme (ses 4 versions -O0 a -O3) sont relies par des lignes. On voit que `-O0` (en haut a gauche) est tres eloigne de `-O2`/`-O3` (en bas a droite), confirmant que l'optimisation transforme profondement la structure du code.
- **A droite** (colore par niveau d'optimisation) : les cercles bleus (`-O0`) sont separes des autres niveaux, montrant que le feature space capture bien la difference entre code optimise et non optimise. Les losanges orange (`-O2`) et triangles rouges (`-O3`) sont souvent superposes, confirmant que ces deux niveaux produisent un IR quasi-identique.

### Les tests adversariaux

On a aussi verifie que le systeme detecte bien les erreurs (pas juste qu'il accepte les bons cas) :

| Test | Ce qu'on verifie | Resultat |
|---|---|---|
| `a + 1` vs `a + 2` | Le verificateur **doit** rejeter cette transformation | Rejete avec contre-exemple |
| `a * 2` vs `a << 1` | Le verificateur **doit** prouver cette equivalence (c'est algebriquement vrai) | Prouve formellement |

Ces tests sont essentiels : ils prouvent que le verificateur ne se contente pas de tout accepter aveuglements.

### Resume : comment savoir si tout va bien

| Metrique | Signe de sante | Signe de probleme |
|---|---|---|
| Stage 1 : accepted | Le plus eleve possible | Un "REJECTED" n'est pas un bug de l'outil -- c'est l'outil qui fait son travail en rejetant une mauvaise optimisation |
| Stage 2 : failed | **Doit etre 0** | Tout chiffre > 0 est un vrai bug |
| Stage 3 : disproved | **Doit etre 0** | Tout chiffre > 0 signifie qu'une optimisation change le comportement du programme |
| Stage 3 : unknown | Normal (voir explication ci-dessus) | Ne pas s'inquieter |
| Unit tests | 12/12 | Tout echec indique un probleme dans un composant |

---

## 10. Glossaire

| Terme | Definition |
|---|---|
| **Compilateur** | Programme qui traduit du code source en code machine executable |
| **IR (Intermediate Representation)** | Representation intermediaire du programme, entre le code source et le code machine |
| **LLVM** | Infrastructure de compilateur open source utilisee par clang, Rust, Swift, etc. |
| **Passe d'optimisation** | Une transformation specifique appliquee au code pour l'ameliorer (ex: supprimer le code mort, inliner une fonction) |
| **Heuristique** | Regle ecrite a la main pour prendre une decision (ex: "inline si < 100 instructions") |
| **Machine Learning (ML)** | Approche ou un modele apprend a partir de donnees au lieu d'utiliser des regles ecrites a la main |
| **SMT Solver (Z3)** | Programme qui resout des problemes logiques ; utilise ici pour prouver que deux programmes sont equivalents |
| **Translation Validation (TV)** | Technique qui verifie qu'une transformation de programme preserve son comportement |
| **YARPGen** | Outil qui genere des programmes C aleatoires sans comportement indefini, utilise pour tester les compilateurs |
| **Propose-then-verify** | Architecture ou un modele ML propose des optimisations, et un verificateur independant les accepte ou les rejette |
| **Inlining** | Remplacer un appel de fonction par le corps de la fonction (evite le cout de l'appel) |
| **Dead Code Elimination (DCE)** | Supprimer le code qui n'est jamais execute ou dont le resultat n'est jamais utilise |
| **Contre-exemple** | Valeur d'entree pour laquelle deux programmes donnent des resultats differents (preuve d'incorrection) |
| **Hill climbing** | Methode de recherche : partir d'une solution, la modifier, garder la modification si elle est meilleure |
| **Preuve formelle** | Demonstration mathematique (pas juste un test) qu'une propriete est vraie pour toutes les entrees possibles |
| **GNN (Graph Neural Network)** | Reseau de neurones specialise pour traiter des donnees structurees en graphe (noeuds + liens) |
| **VICReg** | Methode d'entrainement auto-supervise (Bardes, Ponce, LeCun 2022) qui empeche l'effondrement des representations par trois termes : variance, invariance, covariance |
| **Embedding / Plongement** | Representation d'un objet (mot, programme, image) sous forme de vecteur de nombres, utilisable par un reseau de neurones |
| **Disentanglement / Factorisation** | Separation d'une representation en sous-parties independantes, chacune capturant un aspect different de l'objet represente |
| **ProgramML** | Format standard pour representer du code compile (IR) comme un graphe avec 3 types de liens : controle, donnees, appels |
| **Centroide** | Point moyen d'un groupe de vecteurs ; chaque membre du groupe est "attire" vers ce point moyen |
