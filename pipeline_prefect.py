"""
pipeline_prefect.py : orchestration du pipeline ML avec Prefect.
Chaque task appelle une fonction définie dans main.py.

Usage :
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow mlflow
"""

import argparse
import os
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task

from main import step_evaluate, step_load, step_prepare, step_save, step_train

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "adult.data")
MODEL_PATH = os.path.join(BASE_DIR, "random_forest_model.joblib")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "preprocessor.joblib")
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
REPO_URL = "https://github.com/Roua-Boulila/ml_project.git"


def run_cmd(command, cwd=None):
    """Exécuter une commande système."""
    subprocess.run(command, cwd=cwd, check=True)  # nosec B603 B607


# ------------------------------- TASKS -------------------------------
@task(name="fetch-project")
def fetch_project():
    """Récupérer le projet depuis Git (sans écraser les modifications locales)."""
    logger = get_run_logger()
    if not os.path.isdir(os.path.join(BASE_DIR, ".git")):
        run_cmd(["git", "clone", REPO_URL, BASE_DIR])
        logger.info("Project cloned (git clone).")
        return

    logger.info("Git repository detected. Checking project status.")
    status = subprocess.run(  # nosec B603 B607
        ["git", "status", "--porcelain"],
        cwd=BASE_DIR,
        check=True,
        capture_output=True,
        text=True,
    )
    if status.stdout.strip():
        logger.info("Skipping automatic git pull to protect local changes.")
        return

    run_cmd(["git", "pull", "--ff-only", "origin", "main"], cwd=BASE_DIR)
    logger.info("Project updated (git pull).")


@task(name="install-dependencies")
def install_dependencies():
    """1) Installer les dépendances."""
    logger = get_run_logger()
    logger.info("Installing project dependencies.")
    run_cmd(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
        cwd=BASE_DIR,
    )
    logger.info("Dependencies installed.")


@task(name="format-code")
def format_code():
    """Formater le code avec Black."""
    logger = get_run_logger()
    logger.info("Formatting Python files.")
    run_cmd(
        [sys.executable, "-m", "black", "--line-length", "100", *CODE_FILES],
        cwd=BASE_DIR,
    )


@task(name="code-quality")
def code_quality():
    """Vérifier la qualité du code avec Flake8."""
    logger = get_run_logger()
    logger.info("Running Flake8.")
    run_cmd(
        [sys.executable, "-m", "flake8", "--max-line-length=100", *CODE_FILES],
        cwd=BASE_DIR,
    )


@task(name="code-security")
def code_security():
    """Analyser la sécurité avec Bandit."""
    logger = get_run_logger()
    logger.info("Running Bandit security analysis.")
    run_cmd([sys.executable, "-m", "bandit", "-q", *CODE_FILES], cwd=BASE_DIR)


@task(name="unit-tests")
def unit_tests():
    """Exécuter les tests unitaires avec Pytest."""
    logger = get_run_logger()
    logger.info("Running unit tests.")
    run_cmd([sys.executable, "-m", "pytest", "test_pipeline.py", "-v"], cwd=BASE_DIR)


@task(name="prepare-data")
def prepare_data_task():
    """2) Préparation des données."""
    logger = get_run_logger()
    result = step_prepare(DATA_PATH)
    logger.info("Data preparation complete.")
    return result


@task(name="train-model")
def train_model_task(X_train, y_train):
    """3) Entraînement du modèle."""
    logger = get_run_logger()
    model = step_train(X_train, y_train)
    logger.info("Model training complete.")
    return model


@task(name="save-model")
def save_model_task(model, preprocessor):
    """4) Sauvegarder le modèle."""
    logger = get_run_logger()
    step_save(model, preprocessor, MODEL_PATH, PREPROCESSOR_PATH)
    logger.info(f"Model saved: {MODEL_PATH}")


@task(name="load-model")
def load_model_task():
    """5) Charger le modèle."""
    logger = get_run_logger()
    model = step_load(MODEL_PATH)
    logger.info(f"Model loaded: {MODEL_PATH}")
    return model


@task(name="evaluate-model")
def evaluate_model_task(model, X_test, y_test):
    """6) Évaluer le modèle."""
    logger = get_run_logger()
    metrics = step_evaluate(model, X_test, y_test)
    logger.info("Model evaluation complete.")
    return metrics


@task(name="launch-api")
def launch_api_task(host: str = "0.0.0.0", port: int = 8000):  # nosec B104
    """Lancer l'API FastAPI avec Uvicorn (Ctrl+C pour arrêter)."""
    logger = get_run_logger()
    logger.info(f"Starting FastAPI on http://{host}:{port} (docs: /docs)")
    run_cmd(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", str(port)],
        cwd=BASE_DIR,
    )


@task(name="launch-mlflow-ui")
def launch_mlflow_task(host: str = "127.0.0.1", port: int = 5000):
    """Lancer l'interface MLflow (Ctrl+C pour arrêter)."""
    logger = get_run_logger()
    logger.info(f"Starting MLflow UI on http://{host}:{port}")
    run_cmd(
        [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            "sqlite:///mlflow.db",
            "--host",
            host,
            "--port",
            str(port),
        ],
        cwd=BASE_DIR,
    )


# ------------------------------- FLOWS -------------------------------
@flow(name="install", log_prints=True)
def flow_install():
    """Installation des dépendances."""
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    """Récupération, dépendances, formatage, qualité, sécurité, tests."""
    fetch_project()
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="all", log_prints=True)
def flow_all():
    """Étapes de code, puis préparation, entraînement, sauvegarde, évaluation."""
    fetch_project()
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    unit_tests()
    X_train, X_test, y_train, y_test, preprocessor = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model, preprocessor)
    evaluate_model_task(model, X_test, y_test)


@flow(name="train", log_prints=True)
def flow_train():
    """Préparation des données + entraînement du modèle."""
    X_train, X_test, y_train, y_test, preprocessor = prepare_data_task()
    train_model_task(X_train, y_train)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    """Chargement du modèle + évaluation."""
    X_train, X_test, y_train, y_test, preprocessor = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, X_test, y_test)


@flow(name="api", log_prints=True)
def flow_api():
    """Lancement de l'API FastAPI (expose /predict)."""
    launch_api_task()


@flow(name="mlflow-ui", log_prints=True)
def flow_mlflow_ui():
    """Lancement de l'interface MLflow."""
    launch_mlflow_task()


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "all": flow_all,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "api": flow_api,
    "mlflow": flow_mlflow_ui,
}


# --------------------------------- CLI ---------------------------------
def main():
    parser = argparse.ArgumentParser(description="Pipeline ML avec Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), required=True)
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
