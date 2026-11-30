from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    roc_auc_score,
    recall_score,
    f1_score,
    fbeta_score,
    balanced_accuracy_score,
    average_precision_score,
    fbeta_score,
    make_scorer
)
from sklearn.metrics import ConfusionMatrixDisplay

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate

from pathlib import Path
import requests
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall ,FBetaScore
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from scikeras.wrappers import KerasClassifier
from hyperfast import HyperFastClassifier
from sklearn.metrics import fbeta_score, make_scorer
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ============================================================
# 1. Chargement et nettoyage des données
# ============================================================

def load_dataset(file_path, columns=None):
    """
    Charge un dataset CSV.
    Entrées :
    - file_path : chemin du fichier.
    - columns : noms des colonnes (facultatif).
    Sortie : df : DataFrame contenant les données.
    """
    if columns is None:
        df = pd.read_csv(file_path)
    else:
        df = pd.read_csv(file_path, header=None, names=columns)
    return df

#Nettoyage des doublons et des observations avec des labels contradictoires dans spambase
def clean_spambase_duplicates(df, target="spam"):
    feature_cols = df.columns.drop(target).tolist()

    # Identifier les observations avec des labels contradictoires
    conflicting = (
        df.groupby(feature_cols, dropna=False)[target]
        .transform("nunique") > 1
    )

    n_conflicting = int(conflicting.sum())

    # Supprimer ces observations
    df_clean = df.loc[~conflicting]

    # Supprimer les doublons exacts
    n_duplicates = int(df_clean.duplicated().sum())
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    summary = {
        "initial_rows": len(df),
        "conflicting_rows_removed": n_conflicting,
        "exact_duplicates_removed": n_duplicates,
        "final_rows": len(df_clean)
    }

    return df_clean, summary


def download_hyperfast_weights():
    """
    Télécharge les poids préentraînés de HyperFast si nécessaire.

    Retourne :
    - path : chemin local du checkpoint.
    """

    url = "https://ndownloader.figshare.com/files/43484094"

    path = Path.home() / "Models" / "HyperFast" / "hyperfast.ckpt"

    # Créer le dossier si nécessaire
    path.parent.mkdir(parents=True, exist_ok=True)

    # Vérifier si le modèle est déjà téléchargé
    if path.exists() and path.stat().st_size > 4_000_000_000:
        print("Poids HyperFast déjà téléchargés.")
        return str(path)

    print("Téléchargement des poids HyperFast...")

    # Télécharger d'abord dans un fichier temporaire
    temp_path = path.with_suffix(".part")

    try:
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()

            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

        # Vérification approximative de la taille du fichier
        if temp_path.stat().st_size < 4_000_000_000:
            raise RuntimeError("Téléchargement incomplet.")

        temp_path.replace(path)

    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    print("Téléchargement terminé !")
    return str(path)

# ============================================================
# 2. Séparation et preprocessing des données
# ============================================================

def split_dataset(df, target, dataset_small_size=False):
    """
    Sépare les variables explicatives (X) et la cible (y), puis divise les données
    en conservant 20 % pour le test. La répartition est stratifiée selon y.

    Entrées :
    - df : dataset complet.
    - target : nom de la colonne cible.
    - dataset_small_size : True pour utiliser une validation croisée à 5 folds
      sur les 80 % d'entraînement ; False pour une répartition 60/20/20.

    Sorties :
    - X_train, y_train : données et labels d'entraînement.
    - X_val, y_val : données et labels de validation (None si petit dataset).
    - X_test, y_test : données et labels du test final.
    - cv : StratifiedKFold à 5 folds (None si grand dataset).
    """

    X = df.drop(columns=target)
    y = df[target]

    # On garde toujours 20% des données pour le test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if dataset_small_size:
        X_val, y_val = None, None
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    else:
        # 25% des 80% restants = 20% du dataset initial
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
        )
        cv = None

    return X_train, X_val, X_test, y_train, y_val, y_test, cv

def preprocess_data(X_train, X_val=None, X_test=None, verbose=True):
    """
    Standardise les variables non binaires.

    Entrées :
    - X_train : données d'entraînement.
    - X_val : données de validation (None pour SPAM).
    - X_test : données de test.

    Sorties :
    - X_train_processed, X_val_processed, X_test_processed : données transformées.
    """

    # Identifier les variables qui ne sont pas binaires (0/1)
    cols_to_scale = [
        col for col in X_train.columns
        if not X_train[col].isin([0, 1]).all()
    ]

    preprocessor = ColumnTransformer(
        [("scale", StandardScaler(), cols_to_scale)],
        remainder="passthrough"
    )

    # Ajuster uniquement sur le train pour éviter le data leakage
    X_train_processed = preprocessor.fit_transform(X_train)

    X_val_processed = (
        preprocessor.transform(X_val) if X_val is not None else None
    )

    X_test_processed = (
        preprocessor.transform(X_test) if X_test is not None else None
    )
    if verbose:
        print("Variables standardisées :", cols_to_scale)

    return X_train_processed, X_val_processed, X_test_processed

# ============================================================
# 3. Visualisation et analyse exploratoire
# ============================================================
def covariance_matrix(X_train, y_train, show_values=True):
    """
    Calcule et affiche la matrice de covariance des variables explicatives.

    Entrées :
    - X_train : DataFrame des variables d'entraînement.
    - y_train : labels (non utilisés dans cette fonction).
    - show_values : affiche ou masque les valeurs sur la heatmap.

    Sortie : cov (matrice de covariance sous forme de DataFrame).
    """

    cov = X_train.cov()
    n = len(X_train.columns)

    plt.figure(figsize=(max(9, n * 0.6), max(7, n * 0.5)))

    sns.heatmap(
        cov,
        cmap="coolwarm",
        center=0,
        annot=show_values,
        fmt=".2f",
        annot_kws={"size": 7}
    )

    plt.title("Covariance Matrix")
    plt.tight_layout()
    plt.show()

    return cov

def scatter_2d(X_train, y_train, pairs):
    """
    Affiche des nuages de points 2D pour visualiser la séparation des classes.

    Entrées :
    - X_train : DataFrame des variables d'entraînement.
    - y_train : labels utilisés pour distinguer les classes.
    - pairs : liste de couples d'indices des variables à représenter.

    Sortie : aucune (affiche les graphiques).
    """

    X = X_train.to_numpy()
    y = y_train.to_numpy()
    feature_names = X_train.columns

    nrows = (len(pairs) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 5 * nrows))

    for ax, (i, j) in zip(axes.flat, pairs):
        for label in np.unique(y):
            mask = (y == label)

            ax.scatter(
                X[mask, i],
                X[mask, j],
                s=10,
                alpha=0.5,
                label=f"Class {int(label)}"
            )

        ax.set_xlabel(feature_names[i])
        ax.set_ylabel(feature_names[j])
        ax.legend()
        ax.grid(alpha=0.2)

    for ax in axes.flat[len(pairs):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def scatter_3d(X_train, y_train, i, j, k):
    """
    Affiche un nuage de points 3D pour visualiser les classes selon 3 variables.

    Entrées :
    - X_train : DataFrame des variables d'entraînement.
    - y_train : labels utilisés pour distinguer les classes.
    - i, j, k : indices des trois variables à représenter.

    Sortie : aucune (affiche le graphique 3D).
    """
    X = X_train.to_numpy()
    y = y_train.to_numpy()
    feature_names = X_train.columns

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    for label in np.unique(y):
        mask = (y == label)

        ax.scatter(
            X[mask, i],
            X[mask, j],
            X[mask, k],
            s=10,
            alpha=0.5,
            label=f"Class {int(label)}"
        )

    ax.set_xlabel(feature_names[i])
    ax.set_ylabel(feature_names[j])
    ax.set_zlabel(feature_names[k])
    ax.legend()

    plt.show()

# ============================================================
# 4. Entraînement et optimisation des modèles
# ============================================================
def optimize_threshold(y_true, probabilities,beta=1,start=0.05, stop=1, step=0.05):
    """
    Détermine le seuil qui maximise le F1-score.

    y_true : vrais labels
    probabilities : probabilités prédites de la classe 1
    - beta=1 : F1-score (équilibre Precision/Recall).
    - beta=2 : F2-score (privilégie le Recall, Diabetes).
    - beta=0.5 : F0.5-score (privilégie la Precision, SPAM).

    Retourne : meilleur seuil
    """
    # Threshold optimization pour maximiser le F1-score
    best_threshold = 0.5
    best_f1 = -1

    for threshold in np.arange(start, stop, step):
        #on convertit les proba en classes selon le seuil testé
        predictions = (probabilities >= threshold).astype(int)
        score = fbeta_score(
            y_true, predictions,
            beta=beta,
            zero_division=0
        )        #on conserve le seuil donnant le meilleur F1-score
        if score > best_f1:
            best_f1 = score
            best_threshold = threshold
    return best_threshold

def cross_validation_rn(
    X_tr,
    y_tr,
    cv,
    units_1=32,
    units_2=16,
    dropout_rate=0.1,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=0,
):
    """Calcule les probabilités  d'un réseau
    de neurones binaire par validation croisée.

    Parameters
    ----------
    X_tr : array-like  
        Matrice des variables  d'entraînement.
    y_tr : array-like 
        Vecteur cible binaire (`0` ou `1`).
    cv : cross-validation splitter
        Objet de découpage scikit-learn 
    
    units_1 : int, default=32
        Nombre d'unités de la première couche cachée passées à
        `create_model_rn`.
    units_2 : int, default=16
        Nombre d'unités de la deuxième couche cachée passées à
        `create_model_rn`.
    dropout_rate : float, default=0.1
        Taux de dropout passé à `create_model_rn`.
    epochs : int, default=50
        Nombre d'époques d'entraînement par fold.
    batch_size : int, default=16
        Taille des mini-batchs lors de l'entraînement.
    validation_split : float, default=0.2
        Proportion des données d'entraînement de chaque fold réservée à la
        validation interne de Keras pendant 
    verbose : int, default=0
        on).

    Returns
    -------
    proba_rn_cv : ndarray of shape (n_samples,)
        Probabilités prédites hors-échantillon (out-of-fold) pour chaque
        observation de `X_tr`.
    """
    X_arr = np.asarray(X_tr)
    y_arr = np.asarray(y_tr).ravel()
    proba_rn_cv = np.zeros(len(y_arr), dtype=float)

    for train_idx, val_idx in cv.split(X_arr, y_arr):
        fold_model = create_model_rn(
            n=X_arr.shape[1],
            units_1=units_1,
            units_2=units_2,
            dropout_rate=dropout_rate,
        )
        fold_model.fit(
            X_arr[train_idx],
            y_arr[train_idx].reshape(-1, 1),
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
        )
        proba_rn_cv[val_idx] = fold_model.predict(X_arr[val_idx], verbose=0).ravel()

    return proba_rn_cv


def logistic_regression(X_train, y_train, X_val=None, y_val=None,
                        cv=None, class_weight=None, verbose=True):
    """
    Entraîne une régression logistique en optimisant ses hyperparamètres
    et son seuil de classification.

    Entrées :
    - X_train, y_train : données d'entraînement et labels associés.
    - X_val, y_val : données de validation (pour le dataset de diabetes).
    - cv : validation croisée à k folds (pour le dataset spam k=5).
    - class_weight : poids des classes pour gérer le déséquilibre.

    Fonctionnement :
    1. Teste plusieurs valeurs de C (0.01, 0.1, 1, 10, 100)
       et deux régularisations (L1 et L2).
    2. Sélectionne les meilleurs hyperparamètres selon l'Average Precision.
    3. Utilise la validation croisée si cv est fourni, sinon X_val et y_val.
    4. Cherche le meilleur seuil.
    5. Calcule la Precision, le Recall, le F1-score, la Balanced Accuracy
       et l'Average Precision.

    Sorties :
    - model : modèle entraîné avec les meilleurs hyperparamètres.
    - best_threshold : seuil de classification retenu.
    - scores : dictionnaire des métriques obtenues sur la validation.
    """

    C_values = [0.01, 0.1, 1, 10, 100] # c controle la force de la régularisation
    penalties = ["l1", "l2"]
    beta=2 if cv is None else 0.5
    #on fixe le solver
    #Celui utilisé par défaut (lbfgs) ne prend pas en charge la régularisation L1

    if cv is not None:
        solver = "liblinear" #adapté aux petits datasets
    else:
        solver = "saga" #adapté aux grands datasets


    model = LogisticRegression(
        solver=solver,
        max_iter=1000,
        class_weight=class_weight,
        random_state=42
    )

    # Hyperparameter tuning
    if cv is not None:
        #cas du petit dataset
        #tester toutes les combinaisons possibles
        search = GridSearchCV(
            model,
            {
                "C": C_values,
                "penalty": penalties
            },
            cv=cv,
            scoring="average_precision" #On sélectionne le modèle qui classe le mieux les exemples positifs selon ses scores de prédiction, en privilégiant la précision et le rappel.
        )

        search.fit(X_train, y_train) #entrainement
        model = search.best_estimator_ #On récupère le modèle qui a les meilleurs hyperparamètres

        #on fait une validation croisée
        probabilities = cross_val_predict(
            model, X_train, y_train,
            cv=cv,
            method="predict_proba" #retourne les proba, pas les classes
        )[:, 1] #on garde les proba de classe 1

        y_true = y_train

    else:
        #cas du grand dataset
        best_score = -1

        for C in C_values:
            for penalty in penalties:
                # Teste chaque combinaison de C et de régularisation
                model.set_params(C=C, penalty=penalty )

                model.fit(X_train, y_train)
                prob = model.predict_proba(X_val)[:, 1]
                score = average_precision_score(y_val, prob)

                # on conserve la combinaison avec la meilleure Average Precision
                if score > best_score:
                    best_score = score
                    best_C = C
                    best_penalty = penalty

        #on selectionne les meilleurs hyperparamètres
        model.set_params(C=best_C, penalty=best_penalty)
        model.fit(X_train, y_train) #on reentraine le modèle

        probabilities = model.predict_proba(X_val)[:, 1]
        y_true = y_val
    # Prédictions avec le seuil optimal
    best_threshold = optimize_threshold(
        y_true,
        probabilities,
        start=0.05,
        stop=1,
        step=0.01,
        beta=beta
    )

    predictions = (probabilities >= best_threshold).astype(int)

    # Évaluation avec notre fonction commune
    scores = evaluate_binary_model(
        model,
        X_val if cv is None else None,
        y_true,
        threshold=best_threshold,
        cv=cv,
        probabilities=probabilities,
        verbose=verbose,
    )

    return model, best_threshold, scores

def engineer_diabetes_features(X):
    X = X.copy()

    # BMI : effets non linéaires et interactions
    X["BMI_squared"] = X["BMI"] ** 2
    X["BMI_x_Age"] = X["BMI"] * X["Age"]
    X["BMI_x_HighBP"] = X["BMI"] * X["HighBP"]
    X["BMI_x_HighChol"] = X["BMI"] * X["HighChol"]
    X["BMI_x_Inactivity"] = X["BMI"] * (1 - X["PhysActivity"])
    X["BMI_x_DiffWalk"] = X["BMI"] * X["DiffWalk"]
    X["Overweight"] = (X["BMI"] >= 25).astype(int)
    X["Obesity"] = (X["BMI"] >= 30).astype(int)
    X["SevereObesity"] = (X["BMI"] >= 35).astype(int)

    # Facteurs cardiovasculaires
    X["HighBP_HighChol"] = X["HighBP"] * X["HighChol"]
    X["CardiometabolicRisk"] = (
        X["HighBP"]
        + X["HighChol"]
        + X["HeartDiseaseorAttack"]
    )
    X["HighBP_x_Age"] = X["HighBP"] * X["Age"]
    X["HighChol_x_Age"] = X["HighChol"] * X["Age"]
    X["HeartDisease_x_Age"] = (
        X["HeartDiseaseorAttack"] * X["Age"]
    )
    X["HighBP_x_HeartDisease"] = (
        X["HighBP"] * X["HeartDiseaseorAttack"]
    )
    X["Stroke_x_HighBP"] = X["Stroke"] * X["HighBP"]
    
    # Etat de santé général
    X["PoorHealthDaysTotal"] = (
        X["MentHlth"] + X["PhysHlth"]
    )
    X["PoorHealthDaysMax"] = X[
        ["MentHlth", "PhysHlth"]
    ].max(axis=1)
    X["GenHlth_x_PhysHlth"] = (
        X["GenHlth"] * X["PhysHlth"]
    )
    X["GenHlth_x_MentHlth"] = (
        X["GenHlth"] * X["MentHlth"]
    )
    X["Age_x_GenHlth"] = X["Age"] * X["GenHlth"]
    X["Age_x_DiffWalk"] = X["Age"] * X["DiffWalk"]

    
    # Mode de vie et facteurs de risque cumulés
    X["LifestyleRiskCount"] = (
        X["Smoker"]
        + (1 - X["PhysActivity"])
        + (1 - X["Fruits"])
        + (1 - X["Veggies"])
        + X["HvyAlcoholConsump"]
    )
    X["Smoker_x_Inactivity"] = (
        X["Smoker"] * (1 - X["PhysActivity"])
    )
    X["HealthBurdenCount"] = (
        X["HighBP"]
        + X["HighChol"]
        + X["HeartDiseaseorAttack"]
        + X["Stroke"]
        + X["DiffWalk"]
    )

    return X


def hyperfast_classifier(X_train, y_train, cat_features=None,
                         n_ensemble=1, batch_size=1024,
                         nn_bias=True, stratify_sampling=False,
                         custom_path=None):
    #from hyperfast import HyperFastClassifier
    """
    Génère un classifieur HyperFast à partir d'une Hypernetwork préentraînée,
    sans fine-tuning des poids du réseau généré.

    Paramètres :
    - X_train : données d'entraînement nettoyées et non standardisées.
    - y_train : labels d'entraînement.
    - cat_features : indices des variables catégorielles (None par défaut).
    - n_ensemble : nombre de classifieurs générés pour combiner leurs prédictions.
    - batch_size : nombre d'observations utilisées par échantillon de génération.
    - nn_bias : active ou désactive la correction par plus proches voisins.
    - stratify_sampling : conserve les proportions des classes lors de l'échantillonnage.

    Retourne :
    - model : modèle HyperFast prêt à effectuer des prédictions.
    """

    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train).ravel()

    if cat_features is None:
        cat_features = []

    model = HyperFastClassifier(
        device="cpu",
        cat_features=cat_features,
        n_ensemble=n_ensemble,
        batch_size=batch_size,
        nn_bias=nn_bias,
        stratify_sampling=stratify_sampling,
        optimization=None,
        custom_path=custom_path
    )

    model.fit(X_train, y_train)

    return model

def create_model_rn(n, units_1, units_2, dropout_rate=0.2,learning_rate=1e-3):
    """Construit et compile un réseau de neurones  pour classification binaire.

    Architecture :
        Entrée (n) -> Dense(units_1, relu) -> Dropout -> Dense(units_2, relu)
        -> Dropout -> Sortie Dense(1, sigmoid).

    Paramètres
    ----------
    n : int
        Nombre de variables explicatives .
    units_1 : int
        Nombre de neurones de la première couche cachée.
    units_2 : int
        Nombre de neurones de la deuxième couche cachée.
    dropout_rate : float
        Proportion de neurones désactivés aléatoirement à chaque étape d'entraînement
         (par défaut 0.2).
    learning_rate : float
        Taux d'apprentissage de l'optimiseur Adam (par défaut 1e-3).

    Retourne
    -------
    keras.Model
        Modèle Keras compilé avec la perte `binary_crossentropy`, l'optimiseur
        `Adam` et les métriques `accuracy`, `precision` et `recall`.
    """
    model = Sequential([
        Input(shape=(n,)),
        Dense(units_1, activation='relu'),
        Dropout(dropout_rate),
        Dense(units_2, activation='relu'),
        Dropout(dropout_rate),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
       metrics=[
            "accuracy",
            Precision(name="precision"),
            Recall(name="recall"),
            FBetaScore(beta=0.5, threshold=0.5, name="f0.5"),
            FBetaScore(beta=1.0, threshold=0.5, name="f1"),
            FBetaScore(beta=2.0, threshold=0.5, name="f2"),
        ],
    )
    return model



def best_epochs ( X_train, y_train,n, units_1, units_2,dropout_rate , class_weight = None):
    """Entraîne un modèle avec arrêt anticipé et affiche la courbe de perte (loss).
    Paramètres
    ----------
    X_train : Features d'entraînement.
    y_train : Cible binaire (0 ou 1) 
    n : int Nombre de variables d'entrée 
    units_1 : int
        Nombre de neurones de la première couche cachée.
    units_2 : int
        Nombre de neurones de la deuxième couche cachée.
    dropout_rate : float
        Taux de dropout appliqué aux couches cachées.
    class weight : Dictionnaire `{classe: poids}` attribuant un multiplicateur de pénalité
        à chaque classe dans la fonction de perte
    Retourne
    -------
    None
        Affiche les métriques de la meilleure époque  et trace la
        courbe de perte 
    """
    model = create_model_rn(n=n, units_1=units_1, units_2=units_2, dropout_rate=dropout_rate )
    early_stop = EarlyStopping(
        monitor= "val_loss",
        patience=10,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=16,
        callbacks=[early_stop],
        class_weight = class_weight,
        verbose=1
    )

    best_epoch = int(history.history['val_loss'].index(min(history.history['val_loss']))) + 1
    best_val_loss = min(history.history['val_loss'])
    print(f"Meilleure époque : {best_epoch} | val_loss min : {best_val_loss:.4f}")

    # Courbe de loss
    plt.figure(figsize=(8, 4))
    plt.plot(history.history['loss'], label='Train loss')
    plt.plot(history.history['val_loss'], label='Validation loss')
    plt.axvline(best_epoch - 1, color='red', linestyle='--', label=f'Meilleure époque ({best_epoch})')
    plt.xlabel('Époques')
    plt.ylabel('Binary Crossentropy')
    plt.title('Évolution de la loss')
    plt.legend()
    plt.grid(True)
    plt.show()



def test_hyperparametres_rn(n,nb_epoch,X_np, y_np ,param_grid,class_weight=None ,metric="f1"):
    """Recherche les meilleurs hyperparamètres par validation croisée stratifiée.
    Paramètres
    ----------
    n : int
        Nombre de variables d'entrée du modèle.
    nb_epoch : int
        Nombre maximal d'époques .
    X_np : variables explicatives.
    y_np :Vecteur cible binaire (0 ou 1).
    Dictionnaire `{classe: poids}` attribuant un multiplicateur de pénalité
    à chaque classe dans la fonction de perte
    Retourne
    -------
    None
        Affiche le meilleur score precision moyen en validation croisée, les meilleurs
        hyperparamètres trouvés ainsi que le nombre d'époques exécutées et la
        meilleure époque lors du réentraînement.
    """
    scorers = {
        "f1": "f1",
        "f0.5": make_scorer(fbeta_score, beta=0.5),
        "f2": make_scorer(fbeta_score, beta=2.0),
        "average_precision": "average_precision",

    }
    if metric not in scorers:
        raise ValueError(
            f"Métrique inconnue : {metric}. Choisir parmi {list(scorers.keys())}"
        )
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )
    clf = KerasClassifier(
        model=create_model_rn,
        model__n=n,
        epochs=nb_epoch,              
        callbacks=[early_stop],
        validation_split=0.2,
        class_weight=class_weight,   
        verbose=0,
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=clf,
        param_grid=param_grid,
        cv=skf,
        scoring=scorers[metric],
        n_jobs=1,
        refit=True,
    )
    grid_result = grid.fit(X_np, y_np)
    hist = grid_result.best_estimator_.history_
    epochs_ran = len(hist["loss"])
    best_epoch = int(hist["val_loss"].index(min(hist["val_loss"]))) + 1

    print(f"Meilleur score CV ({metric}) : {grid_result.best_score_:.4f}")
    print("Meilleurs hyperparamètres :", grid_result.best_params_)
    print(f"Époques exécutées (refit) : {epochs_ran} | Meilleure époque (val_loss) : {best_epoch}")


def hyp_lda_pipeline(
    X,
    y,
    cv,
    param_grid=None,
    scoring="f1",
    use_scaler=True,
    verbose=True,
):
    """Recherche les meilleurs hyperparamètres d'un pipeline LDA via ,
    puis entraîne le modèle final sur `(X, y)`.
    """
    if param_grid is None:
        param_grid = [
            {
                "lda__solver": ["svd"],
                "lda__shrinkage": [None],
                "lda__tol": [1e-6, 1e-4, 1e-2],
                "lda__priors": [None, [0.87, 0.13], [0.80, 0.20], [0.75, 0.25], [0.70, 0.30]],
            },
            {
                "lda__solver": ["lsqr", "eigen"],
                "lda__shrinkage": [None, "auto", 0.05, 0.1, 0.3, 0.5, 0.7, 0.9],
                "lda__tol": [1e-6, 1e-4, 1e-2],
                "lda__priors": [None, [0.87, 0.13], [0.80, 0.20], [0.75, 0.25], [0.70, 0.30]],
            },
        ]
    if isinstance(scoring, str):
        key = scoring.lower().replace("_", "")
        if key in {"f1", "f1.0"}:
            metric = make_scorer(f1_score, zero_division=0)
        elif key in {"f0.5", "f05"}:
            metric = make_scorer(fbeta_score, beta=0.5, zero_division=0)
        elif key in {"f2", "f2.0"}:
            metric = make_scorer(fbeta_score, beta=2.0, zero_division=0)
        else:
            metric = scoring
    else:
        metric = scoring
    steps = []
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("lda", LinearDiscriminantAnalysis()))
    pipeline = Pipeline(steps)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=metric,
        cv=cv,
        refit=False,
        n_jobs=1,
    )
    search.fit(X, y)

    pipeline.set_params(**search.best_params_)
    pipeline.fit(X, y)

    results_df = (
        pd.DataFrame(search.cv_results_)
        .sort_values("mean_test_score", ascending=False)
        .reset_index(drop=True)
    )

    if verbose:
        print("Meilleurs hyperparamètres :", search.best_params_)
        print(f"Meilleur score ({scoring}) : {search.best_score_:.4f}")

    return pipeline, search.best_params_, results_df
# ============================================================
# 5. Évaluation des modèles
# ============================================================


def evaluate_binary_model(model, X, y, threshold=0.5,
                        cv=None, probabilities=None,
                        verbose=True):
    """
    Évalue un modèle de classification binaire.

    Paramètres :
    - model : modèle entraîné.
    - X, y : données et labels à évaluer.
    - threshold : seuil de classification.
    - cv : None pour Diabetes.
    - probabilities : probabilités déjà calculées (facultatif).

    Retourne :
    - scores : dictionnaire des métriques.
    """

    # Calculer les probabilités
    if probabilities is None:
        probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    # Matrice de confusion
    cm = confusion_matrix(y, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Calcul des métriques
    scores = {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions, zero_division=0),
        "F1": f1_score(y, predictions, zero_division=0),
        "F2": fbeta_score(y, predictions, beta=2, zero_division=0),
        "F0.5": fbeta_score(y, predictions, beta=0.5, zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y, predictions),
        "PR-AUC": average_precision_score(y, probabilities),
        "ROC-AUC": roc_auc_score(y, probabilities),
        "False Positives": int(fp),
        "False Negatives": int(fn)
    }

    if verbose:  
        # Affichage des métriques prioritaires
        if cv is None:
            print("\n--- Métriques choisies pour Diabetes ---")
            selected_metrics = ["Balanced Accuracy", "Precision", "F2"]
        else:
            print("\n--- Métriques choisies pour SPAM ---")
            selected_metrics = ["Accuracy", "Recall", "F0.5"]

        for name in selected_metrics:
            print(f"{name}: {scores[name]:.3f}")

        # Autres métriques, sans répétition
        print("\n--- Autres métriques ---")

        for name, value in scores.items():
            if name not in selected_metrics:
                if name in ["False Positives", "False Negatives"]:
                    print(f"{name}: {value}")
                else:
                    print(f"{name}: {value:.3f}")

        # Matrice de confusion graphique
        fig, ax = plt.subplots(figsize=(5, 4))

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Classe 0", "Classe 1"]
        )

        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)

        ax.set_title("Matrice de confusion")
        plt.tight_layout()
        plt.show()

    return scores


def evaluate_cross_validation(model, X, y, cv):
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "f0.5": make_scorer(fbeta_score, beta=0.5),
        "f2": make_scorer(fbeta_score, beta=2),
        "average_precision": "average_precision",
        "roc_auc": "roc_auc"
    }

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )
    return pd.DataFrame(scores)

def summarize_binary_model(model, X, y, name):
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    return {
        "model": name,
        "accuracy": accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_proba),
        "pr_auc_ap": average_precision_score(y, y_proba),
    }

