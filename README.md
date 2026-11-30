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

Les principales bibliothèques utilisées sont `numpy`, `pandas`, `scikit-learn`, `matplotlib` et `seaborn`. Les modèles utilisent aussi `xgboost`, `tensorflow` et `scikeras`. L’analyse des variables de Diabetes utilise `shap`. HyperFast utilise `torch`, `hyperfast` et `requests`.

## 4. Découpage des données et prévention du data leakage

Le découpage est stratifié afin de conserver des proportions de classes comparables.

| Dataset | Train | Validation | Test final |
|---|---:|---|---:|
| **Diabetes** | 60 % | 20 % | 20 % |
| **SPAM** | 80 % | Validation croisée stratifiée à 5 folds sur le train | 20 % |

**Pourquoi deux stratégies de validation ?**

- **Diabetes — 60 % entraînement, 20 % validation, 20 % test.** Avec 253 680 observations, le jeu de validation contient à lui seul 50 736 observations. Il permet de comparer les hyperparamètres et de choisir le seuil de décision.
- **Spambase — 80 % entraînement, 20 % test, avec validation croisée sur les 80 %.** Le fichier brut ne contient que 4 601 observations. Réserver un jeu de validation fixe réduirait davantage le nombre d’exemples disponibles pour l’entraînement. Avec cinq plis stratifiés, chaque observation des 80 % sert une fois à la validation et quatre fois à l’entraînement. Après le choix des hyperparamètres, le modèle peut être réentraîné sur les 80 % complets.

- On standardise seulement les variables qui ne sont pas binaires, lorsque le modèle en a besoin (notamment la régression logistique et le KNN).
- En validation croisée, le scaler doit être ajusté à l'intérieur de chaque fold.
- Ne jamais rééquilibrer ou ajuster le preprocessing sur `X_val` ou `X_test`. Le jeu de test doit rester indépendant jusqu'à l'évaluation finale.

### Analyse exploratoire de Diabetes

Le jeu de données BRFSS 2015 contient 253 680 observations, 21 variables explicatives et la cible binaire `Diabetes_binary`. Aucune valeur manquante n’a été détectée dans le fichier. Les variables combinent des indicateurs binaires, des catégories ordonnées (âge, santé générale, revenu, éducation) et des mesures numériques (IMC et nombres de jours de mauvaise santé physique ou mentale).

- **Déséquilibre des classes.** La classe positive représente 13,9 % des observations. Prédire systématiquement la classe majoritaire donnerait 86,1 % d’accuracy et un rappel nul pour la classe positive. Le découpage stratifié préserve la répartition des classes, et le rappel et le F2 permettent de suivre la capacité à détecter les cas positifs.
- **Profils identiques.** Parmi les profils définis par les 21 variables explicatives, 1 566 sont associés aux deux classes. Ce résultat montre que les caractéristiques enregistrées ne suffisent pas toujours à distinguer les classes et appuie la décision de conserver les observations.
- **Distributions.** L’IMC est asymétrique vers les valeurs élevées. Sa médiane est de 31 en classe 1 contre 27 en classe 0, avec un chevauchement entre les deux groupes. Les nombres de jours de mauvaise santé physique et mentale se concentrent à 0 et présentent un second pic à 30 jours.
- **Associations avec la cible.** La proportion de cas positifs est plus élevée chez les répondants qui déclarent notamment de l’hypertension ou des difficultés à marcher. Elle est plus faible chez ceux qui déclarent pratiquer une activité physique. Les corrélations de Spearman avec la cible restent inférieures à 0,30 en valeur absolue. Ces résultats décrivent des associations observées et justifient d’évaluer la contribution de plusieurs variables ensemble.

![Répartition des classes Diabetes avec effectifs et pourcentages](assets/diabetes_eda_classes.png)

![Proportion de classe positive en fonction des caractéristiques binaires](assets/diabetes_eda_associations.png)

Ces graphiques décrivent l’ensemble du fichier. Toute sélection de variables guidée par la cible doit s’appuyer sur les données d’entraînement pour préserver l’indépendance du test. [Notebook d’analyse exploratoire Diabetes](EDA/Visualisation_diabete.ipynb)

### Analyse exploratoire de Spambase

Le fichier brut contient 4 601 e-mails et 57 variables explicatives numériques. Elles mesurent la fréquence de 48 mots et de 6 caractères, ainsi que 3 statistiques sur les suites de majuscules. Aucune valeur manquante n’a été détectée. La cible `spam` vaut 1 pour un spam et 0 pour un e-mail légitime.

- **Répartition des classes.** Le fichier contient 1 813 spams (39,4 %) et 2 788 e-mails légitimes (60,6 %). Le découpage stratifié préserve ces proportions. La précision et le F0.5 servent à privilégier la limitation des faux positifs, c’est-à-dire des e-mails légitimes classés comme spam.
- **Distributions et échelles.** Plusieurs fréquences sont souvent nulles, et certaines variables présentent des valeurs élevées peu fréquentes. Le notebook utilise `log1p` pour rendre leurs histogrammes lisibles. Les différences d’échelle motivent la standardisation pour les modèles sensibles aux distances, comme KNN et SVM.
- **Signaux liés à la classe.** Les mots `free` et `remove` et les caractères `$` et `!` apparaissent plus souvent dans les spams de cet échantillon. À l’inverse, `hp` apparaît plus souvent dans les e-mails légitimes. Ce dernier signal peut dépendre de la provenance des messages, ce qui limite sa généralisation à d’autres collections.
- **Doublons et redondance.** Le fichier contient 391 répétitions exactes et 3 profils de variables associés aux deux classes. Certaines fréquences, comme celles de `415` et `857`, sont aussi fortement corrélées. Toute sélection de variables à partir de ces observations doit être évaluée sur les données d’entraînement.

![Répartition des classes Spambase avec effectifs et pourcentages](assets/spam_eda_classes.png)

![Pourcentage d’e-mails contenant certains mots ou caractères dans chaque classe](assets/spam_eda_presence.png)

Les graphiques décrivent le fichier brut, avant nettoyage et découpage. [Notebook d’analyse exploratoire Spambase](EDA/Visualisation_spam.ipynb)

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


### Feature Engineering et Feature Importance — Diabetes

**Objectif**

Nous avons étudié l'intérêt de créer de nouvelles variables à partir des 21 caractéristiques initiales du dataset Diabetes. L'objectif était de mieux représenter les relations non linéaires, les interactions entre facteurs de risque et le cumul de certaines caractéristiques de santé.

Au total, **25 variables supplémentaires** ont été construites, portant le nombre de features de **21 à 46**.

**Variables créées**

| Catégorie | Variables ajoutées | Objectif |
|---|---|---|
| Transformations de l'IMC | `BMI_squared`, `Overweight`, `Obesity`, `SevereObesity` | Modéliser des effets non linéaires et des seuils d'IMC. |
| Interactions avec l'IMC | `BMI_x_Age`, `BMI_x_HighBP`, `BMI_x_HighChol`, `BMI_x_Inactivity`, `BMI_x_DiffWalk` | Étudier les interactions entre IMC, âge, facteurs cardiovasculaires et mobilité. |
| Risques cardiovasculaires | `HighBP_HighChol`, `CardiometabolicRisk`, `HighBP_x_Age`, `HighChol_x_Age`, `HeartDisease_x_Age`, `HighBP_x_HeartDisease`, `Stroke_x_HighBP` | Représenter le cumul et les interactions des facteurs cardiovasculaires. |
| État de santé général | `PoorHealthDaysTotal`, `PoorHealthDaysMax`, `GenHlth_x_PhysHlth`, `GenHlth_x_MentHlth`, `Age_x_GenHlth`, `Age_x_DiffWalk`, `HealthBurdenCount` | Combiner les indicateurs de santé générale, physique et de mobilité. |
| Mode de vie | `LifestyleRiskCount`, `Smoker_x_Inactivity` | Représenter le cumul de certains facteurs liés au mode de vie. |

Ces variables sont calculées à partir des caractéristiques existantes, sans utiliser les étiquettes de classification.

**Analyse de l'importance des variables**

Afin d'étudier l'apport des nouvelles features, nous avons utilisé trois méthodes complémentaires :

1. **SHAP (SHapley Additive exPlanations)** : calcul des contributions des variables aux prédictions d'un modèle XGBoost entraîné sur les 46 features.
2. **Regroupement des variables corrélées** : clustering hiérarchique fondé sur les corrélations absolues de Spearman, avec un seuil de distance de 0,15. Les 46 variables ont été réparties en **30 groupes**.
3. **Grouped Permutation Importance** : permutation simultanée des variables d'un même groupe, en appliquant le même mélange de lignes. L'importance est mesurée par la diminution d'Average Precision.

Les groupes présentant les plus fortes baisses d'Average Precision sont notamment :

| Groupe de variables | Baisse d'Average Precision |
|---|---:|
| `BMI`, `BMI_squared` | 0.0636 |
| `CardiometabolicRisk`, `HealthBurdenCount` | 0.0618 |
| `Age_x_GenHlth` | 0.0271 |
| `GenHlth` | 0.0258 |
| `Age`, `BMI_x_Age` | 0.0187 |

Ces résultats mettent notamment en évidence l'importance de l'IMC, de l'âge et de plusieurs indicateurs liés à l'état de santé.

**Feature Selection et étude d'ablation**

À partir du classement par permutation groupée, nous avons retenu les **15 groupes les plus importants** présentant une baisse d'Average Precision positive, soit **25 variables sélectionnées**.

Pour mesurer l'intérêt de cette sélection, nous avons réentraîné XGBoost avec les mêmes hyperparamètres selon trois configurations :

| Configuration | Nombre de features | Average Precision | Meilleur F2 |
|---|---:|---:|---:|
| Variables originales | 21 | **0.4345** | **0.6064** |
| Feature Engineering | 46 | **0.4345** | 0.6059 |
| Feature Selection | 25 | 0.4315 | 0.6037 |

*Résultats obtenus sur le jeu de validation Diabetes. Le meilleur F2 est calculé en recherchant le seuil optimal sur ce même jeu.*

**Conclusion**

L'ajout de 25 variables n'a pas amélioré les performances de nos modèles sur le jeu de validation.

Ces résultats suggèrent que nos modèles exploitent déjà efficacement les informations présentes dans les 21 variables originales, notamment grâce à sa capacité à modéliser des interactions et des relations non linéaires.

Nous avons donc conservé **les 21 variables originales pour le modèle XGBoost final**. L'analyse SHAP et la permutation groupée restent utiles pour interpréter les prédictions et étudier la redondance entre les caractéristiques.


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

### Feature Engineering et Feature Importance
Nous avons choisi de conserver l'ensemble des 57 variables du dataset SPAM en raison de sa dimension modérée et de leur pertinence potentielle pour la classification. La sélection de variables n'ayant pas apporté d'amélioration significative des performances sur le dataset Diabetes, et nos premiers tests sur SPAM ayant confirmé ce même constat, nous avons préféré conserver toutes les variables afin d'éviter une éventuelle perte d'information.

## 5. Gestion du déséquilibre des classes

La classe positive représente environ **13,9 %** des observations dans Diabetes et **39,4 %** des e-mails du fichier brut Spambase. La fréquence des classes et le coût des erreurs guident deux choix différents. Pour Diabetes, on cherche à éviter de manquer des cas positifs, donc à limiter les **faux négatifs**. Pour Spambase, on cherche à éviter de bloquer des e-mails légitimes, donc à limiter les **faux positifs**.

### Découpage des données

Le découpage stratifié conserve la proportion de chaque classe dans les jeux d’entraînement, de validation et de test.
Pour Spambase, la stratification s’applique aussi aux cinq plis de validation croisée sur le train.

### Entraînement

On peut modifier l’importance des erreurs de chaque classe pendant l’ajustement du modèle. Une pondération plus forte de la classe positive donne davantage d’importance à ses exemples pendant l’entraînement.

Une autre approche consiste à rééquilibrer les classes par suréchantillonnage de la classe minoritaire ou sous-échantillonnage de la classe majoritaire. Cependant, ces méthodes présentent certaines limites : le suréchantillonnage par duplication peut favoriser le surapprentissage, tandis que les méthodes d'interpolation comme SMOTE risquent de générer des observations peu réalistes compte tenu des nombreuses variables binaires et discrétisées du dataset (surtout pour Diabete). Le sous-échantillonnage entraîne quant à lui une perte potentielle d'informations. Nous avons donc privilégié la pondération des classes et l'optimisation du seuil de décision, qui permettent de mieux prendre en compte le déséquilibre sans modifier la distribution des données d'entraînement.

Les leviers dépendent du modèle et des options proposées par les bibliothèques Python.

| Méthode | Levier disponible |
|---|---|
| Régression logistique, SVM et Random Forest (scikit-learn) | `class_weight` permet de tester des poids calculés avec `"balanced"`, des poids personnalisés ou l’absence de pondération. |
| LDA (scikit-learn) | `priors` permet de modifier les probabilités a priori des classes. |
| KNN (scikit-learn) | `weights="distance"` pondère les votes selon la distance au voisin. Pour agir sur le déséquilibre, on peut travailler sur le seuil de décision ou tester un rééchantillonnage du train. |
| XGBoost | `scale_pos_weight` ajuste l’importance de la classe positive pendant l’entraînement. |
| Réseau de neurones (Keras) | `class_weight` permet de pondérer la contribution de chaque classe à la fonction de perte. |
| HyperFast | `stratify_sampling` préserve les proportions de classes dans l’échantillonnage interne. L’ajustement du seuil permet ensuite d’adapter la décision à l’objectif du jeu de données. |

### Validation et choix du seuil

Une fois les scores de prédiction obtenus, le seuil détermine quels exemples sont classés positifs. Pour **Diabetes**, on choisit sur le jeu de validation le seuil qui maximise le **F2**, qui privilégie le rappel. Pour **Spambase**, on choisit le seuil qui maximise le **F0.5**, qui privilégie la précision, à partir de prédictions hors pli.

#### Exemples: 
**Diabetes** Au seuil de 0,42, le F2 atteint 0,600. On voit ci-dessous comment la baisse du seuil réduit les cas positifs manqués.

![Courbe précision-rappel et matrice de confusion par seuil sur la validation Diabetes](assets/diabetes_seuil_validation.gif)

**Spambase** Au seuil de 0,54, le F0.5 atteint 0,921. On voit ci-dessous n comment la hausse du seuil réduit le nombre d’e-mails légitimes classés comme spam.

![Courbe précision-rappel et matrice de confusion par seuil sur les prédictions hors pli Spambase](assets/spam_seuil_validation.gif)

### Test final

On applique le modèle et le seuil retenus au jeu de test, qui conserve sa répartition naturelle. Pour Diabetes, on rapporte le **F2**, le **rappel** et le nombre de **faux négatifs**. Pour Spambase, on rapporte le **F0.5**, la **précision** et le nombre de **faux positifs**.

## 6. Modèles de classification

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


![Quatre familles de modèles. Modèles linéaires et à marge avec la régression logistique, le LDA et le SVM. Plus proches voisins avec KNN. Ensembles d’arbres avec Random Forest et XGBoost. Approches neuronales avec le réseau de neurones et HyperFast.](assets/familles_modeles.png)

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
| Configuration initiale | `LogisticRegression(solver="saga", class_weight="balanced", max_iter=1000)` avant recherche | `LogisticRegression(solver="liblinear", class_weight=None, max_iter=1000)` avant recherche |
| Seuil exploratoire précédent | Non évalué séparément | Non évalué séparément |
| Hyperparamètres finaux | `solver=saga`, `class_weight="balanced"` | `solver=liblinear`, `class_weight=None` |
| Seuil optimisé (F2 / F0.5) | 0.42 | 0.54 |
| Balanced Accuracy / Accuracy sur test | 0.745 | 0.9180 |
| Precision sur test | 0.282 | 0.9105 |
| Recall sur test | 0.835 | 0.8806 |
| F2 / F0.5 sur test | 0.600 | 0.9044 |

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
| **Principe** | Le LDA estime une moyenne par classe et une matrice de covariance commune. Il en déduit une frontière de décision linéaire. |
| **Motivation du choix** | Comparer à la régression logistique une autre méthode linéaire, fondée sur la distribution des variables dans chaque classe. |
| **Spécifications** | Les essais utilisent des variables standardisées et comparent plusieurs solveurs et niveaux de régularisation de la covariance. |
| **Gestion du déséquilibre** | Les probabilités a priori sont testées sur Diabetes. Pour SPAM, elles sont estimées à partir du train. Le seuil de décision est ensuite ajusté. |
| **Avantages** | Modèle rapide et relativement simple à interpréter. La régularisation aide lorsque des variables sont corrélées. |
| **Inconvénients** | La frontière reste linéaire. Les hypothèses de covariance commune et de distribution gaussienne par classe peuvent être peu adaptées à certaines variables. |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées |
|---|---|---|
| `solver` | Méthode de calcul des discriminants. | `svd`, `lsqr`, `eigen` |
| `shrinkage` | Régularisation de la covariance. | `None`, `auto`, 0,05, 0,1, 0,3, 0,5, 0,7, 0,9 avec `lsqr` ou `eigen`. |
| `tol` | Tolérance du solveur `svd` pour estimer le rang. | 10⁻⁶, 10⁻⁴, 10⁻². La grille propose aussi ces valeurs pour les autres solveurs, où elles ne changent pas l’ajustement. |
| `priors` | Probabilités a priori des classes 0 et 1. | Diabetes compare `None` et des probabilités positives de 0,13, 0,20, 0,25 et 0,30. SPAM utilise `None`. |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Configuration initiale | LDA avec paramètres par défaut | `StandardScaler` et LDA avec paramètres par défaut |
| Seuil exploratoire précédent | 0.50 (règle de décision de la grille) | 0.50 (règle de décision par défaut) |
| Hyperparamètres finaux | `solver=lsqr`, `shrinkage=0.9`, `priors=[0.70, 0.30]` | `solver=lsqr`, `shrinkage=0.05`, `priors=None` |
| Seuil optimisé (F2 / F0.5) | 0.11 | 0.37 |
| Balanced Accuracy / Accuracy sur test | 0.727 | 0.9203 |
| Precision sur test | 0.267 | 0.9085 |
| Recall sur test | 0.817 | 0.8896 |
| F2 / F0.5 sur test | 0.578 | 0.9047 |

Pour Diabetes, la grille utilise la validation dédiée, puis le LDA est ajusté sur le train seul. Le seuil est choisi sur la validation avant d’être appliqué au test. Pour SPAM, les hyperparamètres sont choisis par Average Precision en validation croisée, puis le seuil est choisi au F0.5 sur les prédictions hors pli.

### 3. Support Vector Machine (SVM)

**Présentation du modèle**

| Élément | Description |
|---|---|
| **Principe** | Le SVM apprend une frontière de décision en maximisant la marge entre les classes, avec une pénalité pour les observations mal séparées. |
| **Motivation du choix** | Comparer une autre frontière linéaire sur Diabetes et mesurer l’intérêt d’une frontière non linéaire sur Spambase. |
| **Spécifications** | Les pipelines optimisés standardisent les variables. Diabetes utilise `LinearSVC` pour limiter le coût sur un grand jeu de données. SPAM compare les noyaux linéaire et RBF avec `SVC`. |
| **Gestion du déséquilibre** | Diabetes teste plusieurs pondérations de classes. Le seuil est ajusté dans les deux notebooks à partir de la marge renvoyée par `decision_function`. |
| **Avantages** | Le noyau RBF permet de modéliser des frontières non linéaires. Le modèle linéaire est adapté au volume de Diabetes. |
| **Inconvénients** | Sensible à l’échelle des variables. L’entraînement avec un noyau RBF devient coûteux lorsque le nombre d’observations augmente. |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées |
|---|---|---|
| `C` | Pénalité des violations de la marge. | Diabetes : 0,0001 à 100 par puissances de dix. SPAM : 0,01, 0,1, 1, 10, 100. |
| `kernel` | Forme de la frontière de décision. | SPAM : `linear`, `rbf`. Diabetes fixe un modèle linéaire. |
| `gamma` | Portée de l’influence des observations avec le noyau RBF. | SPAM : `scale`, 0,0001, 0,001, 0,01, 0,1, 1. |
| `class_weight` | Pondération des erreurs de chaque classe. | Diabetes : `None`, `balanced` ou un poids positif de 2, 3, 4 ou 5 pour un poids négatif de 1. |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Configuration initiale | `LinearSVC(C=1.0, class_weight="balanced")` | `SVC(kernel="rbf", C=1.0, gamma="scale")` |
| Seuil exploratoire précédent | 0 (marge par défaut) | 0 (marge par défaut) |
| Hyperparamètres finaux | `C=0.0001`, `class_weight={0: 1, 1: 3}` | `kernel=rbf`, `C=10`, `gamma=0.01` |
| Seuil optimisé (F2 / F0.5) | −0.3252 | 0.3674 |
| Balanced Accuracy / Accuracy sur test | 0.746 | 0.9346 |
| Precision sur test | 0.292 | 0.9575 |
| Recall sur test | 0.811 | 0.8746 |
| F2 / F0.5 sur test | 0.598 | 0.9397 |

La recherche sélectionne les hyperparamètres par Average Precision, en validation croisée à trois plis pour Diabetes et à cinq plis pour SPAM. Les seuils du SVM s’appliquent à la marge de décision. Le F0.5 enregistré de 0,930 pour SPAM provient des prédictions hors pli.


### 4. K-Nearest Neighbors (KNN)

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
| **Principe** | Le KNN classe une observation selon le vote de ses voisins les plus proches dans le jeu d’entraînement. |
| **Motivation du choix** | Évaluer si des observations proches dans l’espace des variables partagent la même classe. |
| **Spécifications** | `StandardScaler` et `KNeighborsClassifier` sont réunis dans un pipeline. Le scaler est ajusté sur les données d’entraînement du découpage utilisé. |
| **Gestion du déséquilibre** | Le seuil est optimisé sur la proportion de votes pour la classe positive. Le poids par distance favorise les voisins proches. |
| **Avantages** | Modèle simple, sans hypothèse de frontière linéaire. |
| **Inconvénients** | Prédictions coûteuses sur un grand train et sensibles à l’échelle des variables et au choix de la distance. |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées |
|---|---|---|
| `n_neighbors` | Nombre de voisins qui participent au vote. | Diabetes : 5, 11, 21, 31. SPAM : 3, 5, 7, 9, 11, 15, 21. |
| `weights` | Poids de chaque voisin dans le vote. | `uniform`, `distance` |
| `metric` | Distance utilisée pour trouver les voisins. | `euclidean`, `manhattan` |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Configuration initiale | `n_neighbors=5`, `weights=uniform`, `metric=euclidean` | `n_neighbors=5`, `weights=uniform`, `metric=euclidean` |
| Seuil exploratoire précédent | 0.50 | 0.50 (vote majoritaire) |
| Hyperparamètres finaux | `n_neighbors=31`, `weights="uniform"`, `metric="manhattan"` | `n_neighbors=21`, `weights="distance"`, `metric="manhattan"` |
| Seuil optimisé (F2 / F0.5) | 0.10 | 0.44 |
| Balanced Accuracy / Accuracy sur test | 0.731 | 0.9310 |
| Precision sur test | 0.269 | 0.9425 |
| Recall sur test | 0.824 | 0.8806 |
| F2 / F0.5 sur test | 0.583 | 0.9294 |

Les recherches utilisent l’Average Precision, sur la validation dédiée pour Diabetes et en validation croisée pour SPAM.


### 5. Random Forest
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
| **Principe** | La forêt ajuste plusieurs arbres sur des échantillons du train et examine un sous-ensemble aléatoire de variables à chaque séparation. Elle moyenne les probabilités prédites par les arbres. |
| **Motivation du choix** | Modéliser des interactions entre variables et comparer un ensemble d’arbres à XGBoost. |
| **Spécifications** | `RandomForestClassifier` utilise les variables brutes. |
| **Gestion du déséquilibre** | Diabetes compare `class_weight=None` et `balanced`. Les deux notebooks optimisent le seuil de décision. |
| **Avantages** | Frontières non linéaires et interactions possibles sans standardisation. |
| **Inconvénients** | Entraînement et stockage plus coûteux lorsque les arbres sont nombreux ou profonds. |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées |
|---|---|---|
| `n_estimators` | Nombre d’arbres. | Diabetes : 100, 200. SPAM : 100, 200, 400. |
| `max_depth` | Profondeur maximale de chaque arbre. | 10, 20, sans limite |
| `min_samples_leaf` | Nombre minimal d’observations dans une feuille. | Diabetes : 1, 5. SPAM : 1, 2, 4. |
| `class_weight` | Pondération des classes pendant l’entraînement. | Diabetes : `None`, `balanced`. Valeur par défaut sur SPAM. |
| `max_features` | Nombre de variables candidates à chaque séparation. | Valeur par défaut sur Diabetes. SPAM : `sqrt`, `log2`. |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Configuration initiale | `n_estimators=100`, `max_depth=None` | `n_estimators=100`, `max_depth=None` |
| Seuil exploratoire précédent | 0.50 | 0.50 (règle de décision par défaut) |
| Hyperparamètres finaux | `n_estimators=100`, `max_depth=10`, `min_samples_leaf=1`, `class_weight=None` | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`, `max_features="log2"` |
| Seuil optimisé (F2 / F0.5) | 0.11 | 0.60 |
| Balanced Accuracy / Accuracy sur test | 0.741 | 0.9560 |
| Precision sur test | 0.268 | 0.9776 |
| Recall sur test | 0.866 | 0.9104 |
| F2 / F0.5 sur test | 0.599 | 0.9634 |


### 6. XGBoost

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
| **Principe** | XGBoost ajoute des arbres successivement pour réduire la fonction de perte du modèle courant. |
| **Motivation du choix** | Évaluer si le boosting capte des interactions utiles entre les variables et améliore la classification. |
| **Spécifications** | `XGBClassifier` utilise un objectif binaire logistique. Les variables sont utilisées sans standardisation. |
| **Gestion du déséquilibre** | Diabetes teste `scale_pos_weight` et choisit un seuil au F2. Pour SPAM, le seuil est ajusté au F0.5 sur les prédictions hors pli. |
| **Avantages** | Modélise les relations non linéaires et permet de régulariser les arbres et leur contribution. |
| **Inconvénients** | Plusieurs réglages influencent le résultat. Le coût augmente avec le nombre d’arbres et de configurations testées. |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées |
|---|---|---|
| `n_estimators` | Nombre d’arbres ajoutés successivement. | Diabetes : 100, 150, 250, 400, 600, 800. SPAM : 100, 200, 400, 600. |
| `max_depth` | Profondeur maximale des arbres. | Diabetes : 2 à 6. SPAM : 3 à 7. |
| `learning_rate` | Contribution de chaque nouvel arbre. | Diabetes : 0,01, 0,02, 0,03, 0,05, 0,07, 0,1, 0,15, 0,2. SPAM : 0,02, 0,03, 0,05, 0,1, 0,15. |
| `scale_pos_weight` | Poids de la classe positive. | Diabetes : 1 à 5 et le rapport négatifs/positifs du train. |
| `min_child_weight`, `reg_lambda` | Contraintes sur les feuilles et régularisation L2. | Diabetes : 1, 2, 3, 5 et 0,5, 1, 3 respectivement. |
| `subsample`, `colsample_bytree` | Fractions d’observations et de variables échantillonnées par arbre. | Diabetes : 0,8 ou 1 pour chaque paramètre. |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Configuration initiale | `n_estimators=100`, `max_depth=3`, `learning_rate=0.1` | `n_estimators=100`, `max_depth=3`, `learning_rate=0.1` |
| Seuil exploratoire précédent | 0.50 | 0.50 (règle de décision par défaut) |
| Hyperparamètres finaux | `n_estimators=800`, `max_depth=2`, `learning_rate=0.07`, `scale_pos_weight=2`, `min_child_weight=2`, `reg_lambda=1`, `subsample=1`, `colsample_bytree=1` | `n_estimators=400`, `max_depth=6`, `learning_rate=0.03` |
| Seuil optimisé (F2 / F0.5) | 0.2039 | 0.77 |
| Balanced Accuracy / Accuracy sur test | 0.751 | 0.9512 |
| Precision sur test | 0.288 | 0.9712 |
| Recall sur test | 0.837 | 0.9045 |
| F2 / F0.5 sur test | 0.606 | 0.9570 |

Diabetes compare 200 configurations au meilleur F2 sur la validation et atteint 0,6064. SPAM sélectionne ses hyperparamètres par Average Precision sur une grille de 100 configurations. Son F0.5 hors pli est de 0,949.


### 7. Réseau de neurones

**Présentation du modèle**

| Élément | Description |
|---|---|
| **Principe** | Réseau dense à deux couches cachées ReLU et une sortie sigmoïde pour la classification binaire. |
| **Motivation du choix** | Tester si un modèle entraîné de bout en bout capte des interactions utiles entre les variables. |
| **Spécifications** | Le réseau Keras utilise Adam, la perte d’entropie croisée binaire et du dropout après chaque couche cachée. Diabetes utilise les variables prétraitées. SPAM utilise les variables brutes. |
| **Gestion du déséquilibre** | Diabetes pondère la perte selon les effectifs de chaque classe. Le seuil est ensuite réglé au F2 pour Diabetes et au F0.5 pour SPAM. |
| **Avantages** | Peut représenter des relations non linéaires entre les variables. |
| **Inconvénients** | Sensible aux réglages d’entraînement et moins directement interprétable qu’un modèle linéaire. |

**Hyperparamètres**

| Hyperparamètre | Sur quoi il agit | Valeurs testées ou utilisées |
|---|---|---|
| `units_1`, `units_2` | Nombre de neurones des deux couches cachées. | Diabetes : 32 ou 64, puis 16 ou 32. SPAM : 16, 32 ou 64, puis 8, 16 ou 32. |
| `dropout_rate` | Fraction d’activations désactivée pendant l’entraînement. | SPAM compare 0,1 et 0,2. Les modèles entraînés pour le réglage du seuil utilisent 0,1. |
| `batch_size` | Nombre d’observations par mise à jour des poids. | SPAM compare 16, 32 et 64. L’entraînement Diabetes affiché utilise 256. |
| `epochs` | Nombre maximal de passages sur les données d’entraînement. | Les entraînements affichés utilisent 11 époques pour Diabetes et 50 pour SPAM. |

**Configurations et résultats**

| | Diabetes | SPAM |
|---|---|---|
| Configuration initiale | 64 puis 32 neurones, `dropout_rate=0.2` | 64 puis 32 neurones, `dropout_rate=0.2` |
| Seuil exploratoire précédent | 0.50 (métriques du premier entraînement) | 0.50 (métriques du premier entraînement) |
| Hyperparamètres finaux | 32 puis 16 neurones, `dropout_rate=0.1`, 11 époques, `batch_size=256` | 32 puis 16 neurones, `dropout_rate=0.1`, 50 époques, `batch_size=16` |
| Seuil optimisé (F2 / F0.5) | 0.45 | 0.73 |
| Balanced Accuracy / Accuracy sur test | 0.746 | 0.9263 |
| Precision sur test | 0.282 | 0.9389 |
| Recall sur test | 0.838 | 0.8716 |
| F2 / F0.5 sur test | 0.601 | 0.9246 |

Pour SPAM, le seuil de 0.73 est calculé sur les prédictions hors pli d’un réseau avec un dropout de 0.2, puis appliqué au modèle final entraîné avec un dropout de 0.1. Le F0.5 hors pli enregistré est de 0.914.

### 8. HyperFast — Transfer Learning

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
| Configuration initiale | n_ensemble=1, batch_size=1024, nn_bias=True, stratify_sampling=True | `n_ensemble=1`, `batch_size=1024`, `nn_bias=True`, `stratify_sampling=True` |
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

| Métrique | DummyClassifier | Logistic Regression | LDA | SVM | KNN | Random Forest | XGBoost | Neural Network | HyperFast |
|---|---|---|---|---|---|---|---|---|---|
| Balanced Accuracy | 0.500 | 0.745 | 0.727 | 0.746 | 0.731 | 0.741 | **0.751** | 0.746 | 0.725 |
| Precision | 0.000 | 0.282 | 0.267 | **0.292** | 0.269 | 0.268 | 0.288 | 0.282 | 0.260 |
| Recall | 0.000 | 0.835 | 0.817 | 0.811 | 0.824 | **0.866** | 0.837 | 0.838 | 0.836 |
| **F2-score** | 0.000 | 0.600 | 0.578 | 0.598 | 0.583 | 0.599 | **0.606** | 0.601 | 0.579 |
| Average Precision (PR-AUC) | — | 0.393 | 0.355 | 0.395 | 0.367 | 0.415 | **0.422** | 0.416 | 0.363 |
| ROC-AUC | — | 0.820 | 0.796 | 0.819 | 0.800 | 0.822 | **0.827** | 0.825 | 0.800 |
| Faux positifs | 0 | 15 039 | 15 872 | 13 889 | 15 841 | 16 760 | 14 614 | 15 077 | 16 856 |
| Faux négatifs | — | 1 165 | 1 296 | 1 336 | 1 244 | **945** | 1 151 | 1 145 | 1 160 |
| Seuil | N/A | 0.42 | 0.11 | −0.3252 | 0.10 | 0.11 | 0.2039 | 0.45 | 0.40 |

**Modèle retenu.** XGBoost au seuil de 0,2039 obtient le meilleur F2 sur le test (0,606), avec 83,7 % de rappel, 28,8 % de précision et une PR-AUC de 0,422. La Random Forest atteint un rappel de 86,6 % et un F2 de 0,599, avec 2 146 faux positifs de plus.

Le seuil du SVM s’applique à la marge de décision. Les résultats KNN, réseau de neurones et HyperFast proviennent des sorties de test enregistrées dans le notebook.

#### SPAM

| Métrique | Random Forest | XGBoost | SVM | KNN | Neural Network | LDA | Logistic Regression | HyperFast* | DummyClassifier |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy | **0.9560** | 0.9512 | 0.9346 | 0.9310 | 0.9263 | 0.9203 | 0.9180 | 0.8966 | ≈ 0.610 |
| Precision | **0.9776** | 0.9712 | 0.9575 | 0.9425 | 0.9389 | 0.9085 | 0.9105 | 0.9079 | 0.000 |
| Recall | **0.9104** | 0.9045 | 0.8746 | 0.8806 | 0.8716 | 0.8896 | 0.8806 | 0.8239 | 0.000 |
| **F0.5-score** | **0.9634** | 0.9570 | 0.9397 | 0.9294 | 0.9246 | 0.9047 | 0.9044 | 0.8897 | 0.000 |
| F1-score | **0.9428** | 0.9366 | 0.9142 | 0.9105 | 0.9040 | 0.8989 | 0.8953 | 0.8638 | 0.000 |
| Average Precision (PR-AUC) | 0.9871 | **0.9889** | 0.9682 | 0.9820 | 0.9507 | 0.9424 | 0.9502 | 0.9503 | — |
| ROC-AUC | 0.9918 | **0.9926** | 0.9798 | 0.9866 | 0.9781 | 0.9615 | 0.9746 | 0.9631 | — |
| False Positives | **7** | 9 | 13 | 18 | 19 | 30 | 29 | 28 | — |
| Seuil optimal | 0.60 | 0.77 | 0.3674 | 0.44 | 0.73 | 0.37 | 0.55 | 0.97 | N/A |

*HyperFast est présenté à titre exploratoire, car Spambase figure parmi les datasets utilisés lors de son méta-entraînement. Ses performances ne sont donc pas directement comparables à celles des autres modèles.*

## 7. Conclusion

Diabetes et Spambase permettent d’évaluer la même démarche de classification binaire sur deux problèmes différents. Diabetes est un grand jeu de données d’enquête avec environ 14 % de cas positifs. Spambase est plus petit et compte environ 39 % de spams avant nettoyage. Le déséquilibre est donc plus marqué dans Diabetes, et les conséquences d’une erreur diffèrent entre les deux tâches.

- **Diabetes — XGBoost au seuil de 0,2039.** Dans une logique de dépistage, manquer un cas positif est l’erreur que l’on cherche surtout à éviter. Le F2 donne davantage de poids au rappel. XGBoost obtient le meilleur F2 sur le test (0,606) et détecte 83,7 % des cas positifs, avec une précision de 28,8 %. La Random Forest détecte 206 cas positifs de plus, au prix de 2 146 fausses alertes supplémentaires. Cette différence montre le compromis entre les cas détectés et le nombre d’alertes à vérifier.
- **Spambase — Random Forest au seuil de 0,60.** Un e-mail légitime envoyé dans les spams risque de passer inaperçu. Le F0.5 donne donc davantage de poids à la précision. La Random Forest obtient le meilleur F0.5 sur le test (0,9634), avec 97,76 % de précision, 91,04 % de rappel et 7 e-mails légitimes classés comme spams. XGBoost classe légèrement mieux les e-mails selon l’Average Precision (0,9889 contre 0,9871), tandis que la Random Forest commet moins de faux positifs au seuil retenu (7 contre 9).

Dans les deux cas, le seuil transforme les scores du modèle en décisions et permet d’ajuster le compromis entre précision et rappel. Les scores F2 et F0.5 reflètent les priorités propres à chaque tâche, ce qui explique pourquoi le modèle retenu diffère d’un jeu de données à l’autre.
