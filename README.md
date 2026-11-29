# Projet de Machine Learning — Classification binaire

Ce projet compare plusieurs méthodes de **classification binaire** sur deux jeux de données : **Diabetes** et **Spambase (SPAM)**. L'objectif est de construire un pipeline commun pour préparer les données, entraîner les modèles, choisir un seuil de décision et comparer leurs performances en tenant compte du **coût différent des erreurs**.

## 1. Jeux de données et objectifs

| Dataset | Taille initiale | Classe 0 | Classe 1 | Déséquilibre approximatif |
|---|---:|---|---|---|
| **Diabetes** (CDC BRFSS) | 253 680 observations | Non diabétique | Diabétique | 86 % / 14 % |
| **SPAM** (UCI Spambase) | 4 601 observations | Email légitime | Spam | 61 % / 39 % |

### Pourquoi des objectifs différents ?

- **Diabetes :** on préfère accepter davantage de **faux positifs** (fausses alertes) plutôt que manquer une personne diabétique (**faux négatif**). On cherche donc surtout un bon **Recall** de la classe 1, avec le **F2-score** comme score de compromis. On surveille également la **Balanced Accuracy** et l'Accuracy. Il s'agit d'une logique de **dépistage**, et non d'un diagnostic médical.
- **SPAM :** on préfère laisser passer quelques spams (**faux négatifs**) plutôt que placer un email légitime dans les spams (**faux positifs**). On privilégie donc la **Precision** de la classe 1, le **F0.5-score**, tout en surveillant l'Accuracy.

## 2. Organisation du code

```text
projet-tml/
├── EDA/
│   ├── diabetes_visualisation.ipynb
│   └── spambase_visualisation.ipynb
├── .gitignore
├── ML_workflow.py
├── README.md
├── diabetes.ipynb
├── diabetes_cleaning.ipynb
├── requirements.txt
└── spambase.ipynb
```


Les fonctions communes développées ou discutées dans `ML_workflow.py` incluent :

- `load_dataset()` : chargement des datasets ; pour SPAM, les noms des variables proviennent du fichier `.names`.
- `clean_spambase_duplicates()` : traitement des doublons et des observations aux labels contradictoires.
- `split_dataset()` : séparation stratifiée entre entraînement, validation et test.
- `preprocess_data()` : standardisation des variables non binaires, à partir du train uniquement.
- `logistic_regression()` : recherche des hyperparamètres et du seuil optimal.
- `optimize_threshold()` : recherche d'un seuil de classification maximisant un F-beta-score.
- `evaluate_binary_model()` : calcul des métriques et visualisation de la matrice de confusion.
- `evaluate_cross_validation()` : scores par fold avec scikit-learn (facultatif).
- `download_hyperfast_weights()` et `hyperfast_classifier()` : téléchargement du checkpoint et utilisation de HyperFast, sans fine-tuning.

## 3. Installation
```bash
python -m pip install -r requirements.txt
```

Les principales bibliothèques utilisées sont `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, ainsi que `imbalanced-learn` pour les expérimentations de rééchantillonnage. HyperFast utilise également `torch`, `hyperfast` et `requests`.

## 4. Découpage des données et prévention du data leakage

Le découpage est stratifié afin de conserver des proportions de classes comparables.

| Dataset | Train | Validation | Test final |
|---|---:|---|---:|
| **Diabetes** | 60 % | 20 % | 20 % |
| **SPAM** | 80 % | Validation croisée stratifiée à 5 folds sur le train | 20 % |

- On standardise seulement les variables qui ne sont pas binaires, lorsque le modèle en a besoin (notamment la régression logistique et le KNN).
- En validation croisée, le scaler doit être ajusté à l'intérieur de chaque fold.
- Ne jamais rééquilibrer ou ajuster le preprocessing sur `X_val` ou `X_test`. Le jeu de test doit rester indépendant jusqu'à l'évaluation finale.

### Nettoyage des données

#### Diabetes

| Analyse | Résultat |
|---|---|
| Observations | 253 680 |
| Variables | Majoritairement binaires (0/1) ou discrétisées en niveaux |
| Doublons exacts | 24 206 (9,5 %) |
| Doublons sur les features | 25 772 |

| Hypothèses | Justification |
|---|---|
| Variables peu détaillées | Les valeurs binaires et discrétisées favorisent les profils identiques |
| Individus différents | Plusieurs personnes peuvent partager les mêmes caractéristiques |
| Absence d'identifiant | Impossible de vérifier s'il s'agit du même individu |
| Labels contradictoires | Des profils identiques peuvent avoir des diagnostics différents |

**Décision : conserver les doublons**, car ils peuvent correspondre à des individus distincts.

#### SPAM

| Analyse | Résultat |
|---|---|
| Observations | 4 601 |
| Variables | Principalement des fréquences de mots et de caractères, ainsi que des statistiques sur les majuscules |
| Doublons exacts | 391 |
| Doublons sur les features | 394 |

| Hypothèses | Justification |
|---|---|
| Variables plus précises | Les fréquences numériques permettent de mieux différencier les emails |
| Emails répétés | Les doublons exacts peuvent surreprésenter certains messages |
| Labels contradictoires | Deux emails différents peuvent partager les mêmes caractéristiques |

**Stratégie :** supprimer les doublons exacts si confirmé dans le notebook de nettoyage, tout en examinant les profils contradictoires.

**Différence principale :** les doublons sont plus plausibles naturellement dans Diabetes (variables binaires et discrétisées), tandis que dans SPAM, les nombreuses fréquences numériques rendent les profils identiques plus remarquables.

## 5. Modèles de classification

### Méthodologie commune

| | Diabetes | SPAM |
|---|---|---|
| Classe positive (1) | Individu diabétique | E-mail indésirable |
| Répartition (classe 0 / classe 1) | 86 % / 14 % | 61 % / 39 % |
| Erreur à limiter | Faux négatifs | Faux positifs |
| Justification | Limiter les cas de diabète non détectés | Éviter de classer des e-mails légitimes comme spam |
| Optimisation du seuil | F2-score | F0.5-score |
| **Métriques principales** | **F2, Recall** | **F0.5, Precision** |
| Métriques complémentaires | Balanced Accuracy, Precision | Accuracy, Recall |
| Validation | Train / Validation / Test (60/20/20) | Train / Test (80/20), CV stratifiée à 5 folds |
| Sélection des hyperparamètres | Jeu de validation | Validation croisée sur le train |
| Optimisation du seuil | Prédictions sur validation | Prédictions hors fold (OOF) |


**Justification de la méthodologie**
- Le F2-score accorde davantage d'importance au Recall, tandis que le F0.5-score favorise la Precision.
- La Balanced Accuracy est privilégiée pour Diabetes en raison du déséquilibre important entre les classes.
- La validation croisée est privilégiée pour SPAM afin de mieux exploiter un dataset de taille plus réduite.

### 1. Régression logistique

<div align="center">
  <img src="assets/logistic_regression.gif"
       alt="Evolution of a logistic regression decision boundary"
       width="300">

  <p><em>Learning a linear decision boundary with logistic regression.</em></p>
  <sub>
    Animation: <a href="https://github.com/ryanholbrook/decision-boundaries-animations">Ryan Holbrook</a> - CC BY 4.0
  </sub>
</div>

**Présentation du modèle**

| Élément | Description |
|---|---|
| **Principe** | Modèle linéaire estimant la probabilité d'appartenance à la classe positive à l'aide d'une fonction sigmoïde. |
| **Motivation du choix** | Modèle de référence permettant d'évaluer l'apport de méthodes de classification plus complexes. |
| **Spécifications** | Standardisation des variables et régularisation L1 ou L2. |
| **Gestion du déséquilibre** | Pondération des classes pendant l'entraînement et optimisation du seuil de classification. |
| **Avantages** | Rapide, interprétable, faible coût de calcul. |
| **Inconvénients** | Frontière de décision linéaire, incapacité à modéliser directement les relations non linéaires. |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées / utilisées |
|---|---|---|
| `C` | Inverse de la force de régularisation : plus C est grand, plus la régularisation est faible. | 0.01, 0.1, 1, 10, 100 |
| `penalty` | Type de régularisation : L1 favorise des coefficients nuls, tandis que L2 réduit leur amplitude. | L1, L2 |
| `class_weight` | Pondération de la contribution de chaque classe à la fonction de coût. | None, balanced, poids personnalisés |
| `solver` | Algorithme utilisé pour optimiser les coefficients du modèle. | Fixé : saga (Diabetes), liblinear (SPAM) |

Le solveur `saga` est privilégié pour Diabetes en raison de la taille importante du dataset, tandis que `liblinear` est adapté au problème de classification binaire SPAM, de taille plus réduite.

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Hyperparamètres | C=1, L1, class_weight={0:1, 1:2} | C=100, L2, balanced |
| Seuil optimisé (F2 / F0.5) | 0.42 | 0.54 |
| Balanced Accuracy / Accuracy sur test | 0.745 | 0.926 |
| Precision sur test | 0.281 | 0.908 |
| Recall sur test | 0.835 |  0.877 |
| F2 / F0.5 sur test | 0.600 | 0.921 |

### 2. Linear Discriminant Analysis (LDA)

<div align="center">
  <img src="assets/lda.gif"
       alt="Linear Discriminant Analysis decision boundary"
       width="300">

  <p><em>Evolution of the LDA decision boundary as more training observations become available.</em></p>

  <sub>
    Animation: <a href="https://mathformachines.com/posts/discriminant-analysis/">Ryan Holbrook</a> - CC BY 4.0
  </sub>
</div>

**Présentation du modèle**

| Élément | Description |
|---|---|
| **Principe** | |
| **Motivation du choix** | |
| **Spécifications** | |
| **Gestion du déséquilibre** | |
| **Avantages** | |
| **Inconvénients** | |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées / utilisées |
|---|---|---|
| | | |
| | | |
| | | |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Hyperparamètres retenus | | |
| Seuil retenu | | |
| Résultats finaux sur test | | |

---

### 3. K-Nearest Neighbors (KNN)

<div align="center">
  <img src="assets/knn.gif"
       alt="KNN decision boundary"
       width="300">

  <p><em>Evolution of the KNN decision boundary as training observations are added.</em></p>

  <sub>
    Animation: <a href="https://github.com/ryanholbrook/decision-boundaries-animations">Ryan Holbrook</a> - CC BY 4.0
  </sub>
</div>

**Présentation du modèle**

| Élément | Description |
|---|---|
| **Principe** | |
| **Motivation du choix** | |
| **Spécifications** | |
| **Gestion du déséquilibre** | |
| **Avantages** | |
| **Inconvénients** | |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées / utilisées |
|---|---|---|
| | | |
| | | |
| | | |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Hyperparamètres retenus | | |
| Seuil retenu | | |
| Résultats finaux sur test | | |

---

### 4. Random Forest
<div align="center">
  <img src="assets/random_forest.gif"
       alt="Random Forest decision boundary"
       width="300">

  <p><em>Evolution of the Random Forest decision boundary as more training observations are added.</em></p>

  <sub>
    Animation: <a href="https://github.com/ryanholbrook/decision-boundaries-animations">Ryan Holbrook</a> - CC BY 4.0
  </sub>
</div>
**Présentation du modèle**

| Élément | Description |
|---|---|
| **Principe** | |
| **Motivation du choix** | |
| **Spécifications** | |
| **Gestion du déséquilibre** | |
| **Avantages** | |
| **Inconvénients** | |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées / utilisées |
|---|---|---|
| | | |
| | | |
| | | |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Hyperparamètres retenus | | |
| Seuil retenu | | |
| Résultats finaux sur test | | |

---

### 5. XGBoost

<div align="center">
  <img src="assets/xgboost_mix.gif"
       alt="XGBoost learning a nonlinear decision boundary"
       width="300">
  <p><em>Evolution of the decision boundary during gradient boosting</em></p>
  <sub>Animation: Ryan Holbrook - CC BY 4.0</sub>
</div>

**Présentation du modèle**

| Élément | Description |
|---|---|
| **Principe** | |
| **Motivation du choix** | |
| **Spécifications** | |
| **Gestion du déséquilibre** | |
| **Avantages** | |
| **Inconvénients** | |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées / utilisées |
|---|---|---|
| | | |
| | | |
| | | |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Hyperparamètres retenus | | |
| Seuil retenu | | |
| Résultats finaux sur test | | |

---

### HyperFast — Transfer Learning

<div align="center">
  <a href="https://doi.org/10.1609/aaai.v38i10.28988">
    <img src="assets/hyperfast_architecture.png"
         alt="HyperFast architecture: hypernetwork generating task-specific classifier weights"
         width="600">
  </a>

  <p>
    <em>HyperFast architecture: a pretrained hypernetwork generates
    the weights of a task-specific classifier.</em>
  </p>

  <sub>
    Source: Bonet et al. (2024) -
    <a href="https://doi.org/10.1609/aaai.v38i10.28988">
      HyperFast: Instant Classification for Tabular Data (AAAI 2024)
    </a>, Figure 1.
  </sub>
</div>

Nous souhaitions initialement appliquer le Transfer Learning aux données tabulaires, comme cela se fait couramment en classification d'images. Cependant, contrairement aux images qui partagent des caractéristiques communes telles que les contours, les formes et les textures, les données tabulaires présentent des structures et des variables très différentes d'un dataset à l'autre. Cela rend le choix d'un modèle préentraîné et son adaptation plus difficiles. Nous avons donc choisi **HyperFast**, un modèle préentraîné sur de nombreuses tâches de classification issues notamment d'OpenML. HyperFast utilise une hypernetwork pour générer directement les poids d'un réseau de classification adapté au dataset cible à partir d'un sous-ensemble de données d'entraînement étiquetées, sans nécessiter de réentraîner l'hypernetwork.

**Présentation du modèle**

| Élément | Description |
|---|---|
| **Principe** | Hypernetwork préentraînée générant les poids d'un réseau de classification à partir d'un sous-ensemble de données d'entraînement étiquetées. |
| **Motivation du choix** | Étudier l'apport du transfert de connaissances par rapport aux modèles entraînés à partir de zéro. |
| **Spécifications** | Checkpoint préentraîné (~4,7 Go), exécution sur CPU. |
| **Gestion du déséquilibre** | Échantillonnage stratifié et optimisation du seuil de classification. |
| **Avantages** | Exploitation d'un préentraînement sur plusieurs tâches, génération rapide d'un classifieur adapté, absence de réentraînement de l'hypernetwork. |
| **Inconvénients** | Checkpoint volumineux, consommation mémoire élevée, coût de calcul sur CPU, sensibilité à l'échantillonnage et calibration des probabilités à vérifier. |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs à tester / utilisées |
|---|---|---|
| `n_ensemble` | Nombre de réseaux générés dont les prédictions sont combinées. | 1, 4 |
| `batch_size` | Nombre d'observations échantillonnées pour générer chaque réseau. | 512, 1024, 2048 |
| `nn_bias` | Ajustement des scores de classification à partir des plus proches voisins. | True, False |
| `stratify_sampling` | Conservation des proportions des classes lors de l'échantillonnage interne. | True, False |

L'augmentation de `n_ensemble` et de `batch_size` permet d'exploiter davantage d'informations issues des données d'entraînement, au prix d'un coût de calcul et d'une consommation mémoire plus importants.

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Configuration initiale | n_ensemble=1, batch_size=1024, nn_bias=True, stratify_sampling=True | Même configuration |
| Seuil exploratoire précédent | 0.05 | 0.98 |
| Hyperparamètres finaux |  n_ensemble=1, batch_size=1024, nn_bias=False, stratify_sampling=True | n_ensemble=1, batch_size=2048, nn_bias=True, stratify_sampling=True |
| Seuil optimisé (F2 / F0.5) | 0.4 | 0.97 |
| Balanced Accuracy / Accuracy sur test | 0.725 | 0.897 |
| Precision sur test | 0.260 |  0.908 |
| Recall sur test | 0.836 | 0.824 |
| F2 / F0.5 sur test |  0.579 | 0.890 |

**Limite méthodologique : risque de data leakage**

Le dataset Spambase figure parmi les jeux de données utilisés lors du méta-entraînement publié d'HyperFast.

Il existe donc un risque de recouvrement entre les données de préentraînement et les données utilisées dans notre projet. Si le checkpoint employé correspond à ce préentraînement, la séparation locale entre les jeux d'entraînement et de test ne suffit pas à garantir l'indépendance des données d'évaluation.

Les résultats d'HyperFast sur SPAM sont ainsi considérés comme exploratoires et doivent être interprétés avec prudence. Ils ne sont pas intégrés directement au classement principal des modèles.

---

### Comparaison finale des modèles

Un DummyClassifier prédisant systématiquement la classe majoritaire peut servir de référence minimale. Pour Diabetes, cette stratégie permettrait d'atteindre environ 86 % d'Accuracy sans détecter aucun cas positif, ce qui illustre les limites de cette métrique sur des données déséquilibrées.

#### Diabetes

| Métrique | DummyClassifier | Logistic Regression | LDA | KNN | Random Forest | XGBoost | HyperFast |
|---|---|---|---|---|---|---|---|
| **Balanced Accuracy** | 0.500 | 0.745 | — | — | — | — | 0.725 |
| **Precision** | 0.000 | 0.281 | — | — | — | — | 0.260 |
| Recall | 0.000 | 0.835 | — | — | — | — | 0.836 |
| **F2-score** | 0.000 | 0.600 | — | — | — | — | 0.579 |
| Seuil | N/A | 0.42 | — | — | — | — | 0.40 |

#### SPAM

| Métrique | DummyClassifier | Logistic Regression | LDA | KNN | Random Forest | XGBoost | HyperFast |
|---|---|---|---|---|---|---|---|
| **Accuracy** | ≈ 0.610 | 0.926 | — | — | — | — | 0.897 |
| Precision | 0.000 | 0.908 | — | — | — | — | 0.908 |
| **Recall** | 0.000 | 0.877 | — | — | — | — | 0.824 |
| **F0.5-score** | 0.000 | 0.921 | — | — | — | — | 0.890 |
| Seuil | N/A | 0.54 | — | — | — | — | 0.97 |

