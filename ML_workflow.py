from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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
    f1_score
)
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    balanced_accuracy_score,
    average_precision_score
)

def load_dataset(file_path):
    df = pd.read_csv(file_path)
    return df

def split_dataset(df, target, dataset_small_size=False):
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

def covariance_matrix(X_train, y_train, show_values=True):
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

def evaluate_binary_model(model, X_val, y_val):
    """
    Évalue un modèle de classification binaire.
    Métriques : Accuracy, Precision, Recall, F1-score,
    Balanced Accuracy, ROC-AUC et PR-AUC.
    """

    # 1. Prédictions et probabilités
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    print("--- Évaluation du modèle ---")

    # 2. Accuracy (Précision globale)
    acc = accuracy_score(y_val, y_pred)
    print(f"Accuracy : {acc * 100:.2f}%")

    # 3. Balanced Accuracy
    balanced_acc = balanced_accuracy_score(y_val, y_pred)
    print(f"Balanced Accuracy : {balanced_acc:.4f}")

    # 4. Matrice de confusion
    cm = confusion_matrix(y_val, y_pred)
    print("\nMatrice de confusion :\n", cm)

    # 5. Rapport de classification
    # (Precision, Recall, F1-score)
    print("\nRapport de classification :\n",
          classification_report(y_val, y_pred))

    # 6. ROC-AUC
    roc_auc = roc_auc_score(y_val, y_prob)
    print(f"ROC-AUC Score : {roc_auc:.4f}")

    # 7. PR-AUC (Average Precision)
    pr_auc = average_precision_score(y_val, y_prob)
    print(f"PR-AUC (Average Precision) : {pr_auc:.4f}")


def evaluate_cross_validation(model, X, y, cv):
    scoring = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]
    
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

   