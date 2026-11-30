# Bibliothèque standard
from pathlib import Path

# Données et visualisation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Apprentissage automatique
from hyperfast import HyperFastClassifier
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Réseaux de neurones
from scikeras.wrappers import KerasClassifier
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.metrics import FBetaScore, Precision, Recall
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# Téléchargement
import requests


# ============================================================
# 1. Chargement et nettoyage des données
# ============================================================

def load_dataset(file_path, columns=None):
    """Charge un CSV.
    Entrées — Chemin du fichier et noms de colonnes facultatifs.
    Sortie — DataFrame chargé."""
    if columns is None:
        df = pd.read_csv(file_path)
    else:
        df = pd.read_csv(file_path, header=None, names=columns)
    return df

#Nettoyage des doublons et des observations avec des labels contradictoires dans spambase
def clean_spambase_duplicates(df, target="spam"):
    """Retire les doublons exacts et les profils aux labels contradictoires.
    Entrées — DataFrame Spambase et nom de la cible.
    Sortie — DataFrame nettoyé et bilan des suppressions."""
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
    """Télécharge le checkpoint HyperFast s’il manque.
    Entrées — Aucune.
    Sortie — Chemin local du checkpoint."""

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
    """Effectue un découpage stratifié des données.
    Entrées — DataFrame, nom de la cible et indicateur de petit dataset.
    Sortie — Variables et labels du train, de la validation et du test, ainsi que la CV éventuelle."""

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
    """Standardise les variables non binaires à partir du train.
    Entrées — Train, validation et test facultatifs, option d’affichage.
    Sortie — Trois jeux transformés, avec None pour les jeux absents."""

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
    """Calcule et affiche la covariance des variables.
    Entrées — Variables d’entraînement, labels non utilisés et option d’annotation.
    Sortie — Matrice de covariance sous forme de DataFrame."""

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
    """Trace des nuages 2D par classe.
    Entrées — Variables, labels et paires d’indices de colonnes.
    Sortie — Aucune valeur retournée. Affiche les graphiques."""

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
    """Trace un nuage 3D par classe.
    Entrées — Variables, labels et trois indices de colonnes.
    Sortie — Aucune valeur retournée. Affiche le graphique."""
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
    """Cherche le seuil qui maximise le F-beta.
    Entrées — Labels, scores, beta, bornes et pas de recherche.
    Sortie — Meilleur seuil de la grille."""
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
    """Calcule les probabilités hors pli du réseau de neurones.
    Entrées — Variables, labels, découpage CV et réglages du réseau et de l’entraînement.
    Sortie — Tableau des probabilités aligné sur les observations."""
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
    """Sélectionne et entraîne une régression logistique, puis règle son seuil.
    Entrées — Train, validation ou CV, pondération et option d’affichage.
    Sortie — Modèle ajusté, seuil retenu et métriques de validation."""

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
    """Crée des variables dérivées pour Diabetes.
    Entrées — DataFrame des variables d’origine.
    Sortie — Copie du DataFrame enrichie."""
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
    """Ajuste un classifieur HyperFast à partir d’un checkpoint.
    Entrées — Train, labels et options de colonnes, d’échantillonnage et de checkpoint.
    Sortie — Classifieur HyperFast ajusté."""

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
    """Construit et compile le réseau binaire Keras.
    Entrées — Nombre de variables, tailles des couches, dropout et taux d’apprentissage.
    Sortie — Modèle Keras compilé."""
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
    """Repère l’époque qui minimise la perte de validation.
    Entrées — Train, labels, architecture et poids de classes facultatifs.
    Sortie — Aucune valeur retournée. Affiche l’époque et les courbes de perte."""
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
    """Compare les hyperparamètres du réseau par validation croisée stratifiée.
    Entrées — Train, labels, dimension d’entrée, nombre d’époques, grille, poids et métrique.
    Sortie — Aucune valeur retournée. Affiche les meilleurs réglages et scores."""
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
    *,
    refit_data=None,
):
    """Sélectionne les paramètres LDA et ajuste le pipeline final.
    Entrées — Données, découpage CV, grille, score, options de scaler et d’affichage. refit_data fournit le train seul si nécessaire.
    Sortie — Pipeline ajusté, meilleurs paramètres et tableau de la recherche."""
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
    X_refit, y_refit = (X, y) if refit_data is None else refit_data
    pipeline.fit(X_refit, y_refit)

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
    """Évalue une classification binaire au seuil choisi.
    Entrées — Modèle et variables ou scores précalculés, labels, seuil et options d’affichage.
    Sortie — Dictionnaire des métriques. Affiche la matrice de confusion si demandé."""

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
    """Évalue un classifieur par validation croisée.
    Entrées — Modèle, variables, labels et découpage CV.
    Sortie — DataFrame des métriques et temps par pli."""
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
    """Résume les performances d’un modèle binaire.
    Entrées — Modèle entraîné, variables, labels et nom du modèle.
    Sortie — Dictionnaire des métriques calculées avec les prédictions du modèle."""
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

