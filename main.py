"""
main.py : orchestre le pipeline ML (Adult Census Income)
avec intégration MLflow.

Exemples :
    python main.py --action train
    python main.py --action evaluate
    python main.py --action predict
"""

import argparse

import mlflow
import mlflow.sklearn

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    setup_mlflow,
    train_model,
)

# --------------------- Configuration MLflow ---------------------

# Run du dernier entraînement : step_evaluate et step_save le reprennent
# pour que paramètres, métriques et modèle soient dans un seul run.
_state = {"run_id": None, "ready": False}

TRACKED_PARAMS = (
    "n_estimators",
    "max_depth",
    "min_samples_leaf",
    "class_weight",
    "random_state",
)


def _init_mlflow():
    """Configure MLflow au premier besoin (pas à l'import du module)."""
    if not _state["ready"]:
        setup_mlflow()
        _state["ready"] = True


def _resume_or_start(run_name):
    """Reprend le run d'entraînement s'il existe, sinon en démarre un."""
    if _state["run_id"]:
        return mlflow.start_run(run_id=_state["run_id"])
    return mlflow.start_run(run_name=run_name)


# --------------------- Fonctions d'étapes ---------------------


def step_prepare(data_path):
    """Charge et prétraite les données."""
    return prepare_data(data_path)


def step_train(X_train, y_train):
    """Entraîne le modèle et l'enregistre dans MLflow."""
    _init_mlflow()
    with mlflow.start_run(run_name="RandomForest_Run") as run:
        _state["run_id"] = run.info.run_id

        model = train_model(X_train, y_train)

        # Hyperparamètres lus depuis le modèle (pas de valeurs en dur)
        params = model.get_params()
        mlflow.log_param("model_type", type(model).__name__)
        mlflow.log_params({name: params[name] for name in TRACKED_PARAMS})

        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            registered_model_name="Adult_Census_Classifier",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print("Model successfully logged to MLflow.")

        return model


def step_save(model, preprocessor, model_path, preprocessor_path):
    """Sauvegarde le modèle et le préprocesseur (et l'artefact MLflow)."""
    save_model(model, model_path)
    save_model(preprocessor, preprocessor_path)

    if _state["run_id"]:
        with mlflow.start_run(run_id=_state["run_id"]):
            mlflow.log_artifact(preprocessor_path, artifact_path="preprocessor")


def step_load(model_path):
    """Charge le modèle sauvegardé."""
    return load_model(model_path)


def step_evaluate(model, X_test, y_test):
    """Évalue le modèle et enregistre les métriques dans MLflow."""
    _init_mlflow()
    metrics = evaluate_model(model, X_test, y_test)

    # Métriques numériques scalaires uniquement
    numeric_metrics = {
        name: value for name, value in metrics.items() if isinstance(value, (int, float))
    }

    with _resume_or_start("RandomForest_Evaluation"):
        mlflow.log_metrics(numeric_metrics)
        mlflow.log_dict(
            {"confusion_matrix": metrics["Confusion Matrix"]},
            "confusion_matrix.json",
        )

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")

    return metrics


# ------------------------------------- CLI -------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline de Machine Learning - Adult Census Income"
    )

    parser.add_argument(
        "--action",
        choices=["train", "evaluate", "predict"],
        required=True,
        help="train : entraîne, évalue et sauvegarde | "
        "evaluate : évalue le modèle sauvegardé | "
        "predict : prédit sur quelques exemples du jeu de test",
    )

    parser.add_argument("--data", default="adult.data", help="Chemin vers le fichier de données")

    parser.add_argument(
        "--model",
        default="random_forest_model.joblib",
        help="Chemin du modèle sauvegardé",
    )

    parser.add_argument(
        "--preprocessor",
        default="preprocessor.joblib",
        help="Chemin du préprocesseur sauvegardé",
    )

    parser.add_argument("--n", type=int, default=5, help="Nombre d'exemples pour --action predict")

    args = parser.parse_args()

    X_train, X_test, y_train, y_test, preprocessor = step_prepare(args.data)

    if args.action == "train":
        model = step_train(X_train, y_train)

        print("\n===== Évaluation =====")
        step_evaluate(model, X_test, y_test)

        step_save(model, preprocessor, args.model, args.preprocessor)

        print(f"\nModèle sauvegardé : {args.model}")
        print("Pipeline terminé avec succès !")

    elif args.action == "evaluate":
        model = step_load(args.model)
        step_evaluate(model, X_test, y_test)

    elif args.action == "predict":
        model = step_load(args.model)

        sample = X_test.head(args.n)
        preds = model.predict(sample)
        probas = model.predict_proba(sample)[:, 1]

        labels = {0: "<=50K", 1: ">50K"}

        for i, (p, pr, real) in enumerate(zip(preds, probas, y_test.head(args.n))):
            print(
                f"Exemple {i + 1}: prédit {labels[p]} "
                f"(proba >50K = {pr:.2f}) | réel {labels[real]}"
            )


if __name__ == "__main__":
    main()
