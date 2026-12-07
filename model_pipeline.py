import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. PREPARE DATA
# --------------------------------------------------


def prepare_data(path, test_size=0.20, random_state=42):

    columns = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education-num",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "native-country",
        "income",
    ]

    df = pd.read_csv(path, names=columns, sep=",", skipinitialspace=True, na_values="?")

    # Nettoyage
    df.dropna(inplace=True)

    # Suppression des colonnes non utilisées
    df.drop(columns=["education", "fnlwgt"], inplace=True)

    # Regroupement des catégories rares
    for col in ["workclass", "native-country"]:
        counts = df[col].value_counts()
        rare_categories = counts[counts < 100].index
        df[col] = df[col].replace(rare_categories, "Other")

    # Transformation logarithmique
    df["capital-gain"] = np.log1p(df["capital-gain"])
    df["capital-loss"] = np.log1p(df["capital-loss"])

    # Encodage de la cible
    y = (df["income"] == ">50K").astype(int)
    X = df.drop(columns=["income"])

    # Colonnes numériques et catégorielles
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    # Préprocesseur
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    # Séparation Train / Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Fit sur Train et transformation de Train et Test
    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)

    return (X_train_p, X_test_p, y_train, y_test, preprocessor)


# --------------------------------------------------
# 2. TRAIN MODEL
# --------------------------------------------------


def train_model(
    X_train, y_train, n_estimators=200, max_depth=16, min_samples_leaf=3, random_state=42
):

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    return model


# --------------------------------------------------
# 3. EVALUATE MODEL
# --------------------------------------------------


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "Confusion Matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    return metrics


# --------------------------------------------------
# 4. SAVE MODEL
# --------------------------------------------------


def save_model(obj, path):

    directory = os.path.dirname(path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    joblib.dump(obj, path)

    print(f"Object saved successfully: {path}")


# --------------------------------------------------
# 5. LOAD MODEL
# --------------------------------------------------


def load_model(path):

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    return joblib.load(path)


def setup_mlflow(tracking_uri=None, experiment_name="Adult_Census_Income"):
    """Configure MLflow tracking."""
    import mlflow

    if tracking_uri is None:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


# --------------------------------------------------
# 7. PREDICT
# --------------------------------------------------


def predict(model, preprocessor, data):
    """Prédit le revenu (<=50K / >50K) pour un individu.

    Args:
        model: modèle entraîné (RandomForest).
        preprocessor: ColumnTransformer ajusté à l'entraînement.
        data (dict): caractéristiques avec les noms de colonnes du dataset
            (ex. "education-num", "capital-gain").

    Returns:
        dict: prediction (0 ou 1), label et probability_over_50K.
    """
    df = pd.DataFrame([data])

    # Même regroupement des catégories rares qu'à l'entraînement
    cat_columns = preprocessor.transformers_[1][2]
    known = dict(zip(cat_columns, preprocessor.named_transformers_["cat"].categories_))
    for col in ["workclass", "native-country"]:
        if df.loc[0, col] not in known[col] and "Other" in known[col]:
            df[col] = "Other"

    # Même transformation logarithmique
    df["capital-gain"] = np.log1p(df["capital-gain"])
    df["capital-loss"] = np.log1p(df["capital-loss"])

    X = preprocessor.transform(df)
    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])

    return {
        "prediction": prediction,
        "label": ">50K" if prediction == 1 else "<=50K",
        "probability_over_50K": round(probability, 4),
    }
