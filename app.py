"""app.py : API REST FastAPI exposant la fonction predict() du modèle."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = "random_forest_model.joblib"
PREPROCESSOR_PATH = "preprocessor.joblib"

app = FastAPI(title="Adult Income API", version="1.0")

# Chargement du modèle depuis le disque au démarrage
model = load_model(MODEL_PATH)
preprocessor = load_model(PREPROCESSOR_PATH)
print(f"Model loaded from {MODEL_PATH}")


class AdultFeatures(BaseModel):
    """Caractéristiques d'un individu (dataset Adult Census Income)."""

    age: int
    workclass: str
    education_num: int
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: float
    capital_loss: float
    hours_per_week: int
    native_country: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 39,
                "workclass": "State-gov",
                "education_num": 13,
                "marital_status": "Never-married",
                "occupation": "Adm-clerical",
                "relationship": "Not-in-family",
                "race": "White",
                "sex": "Male",
                "capital_gain": 2174,
                "capital_loss": 0,
                "hours_per_week": 40,
                "native_country": "United-States",
            }
        }
    }


@app.get("/")
def index():
    """Vérifie que l'API est en ligne."""
    return {"status": "ok", "message": "Adult Income API"}


@app.post("/predict")
def predict_endpoint(features: AdultFeatures):
    """Effectue une prédiction à partir des caractéristiques fournies.

    Returns:
        dict: prediction (0 ou 1), label (<=50K / >50K) et probabilité.

    Raises:
        HTTPException: si une erreur survient pendant la prédiction.
    """
    try:
        data = {
            "age": features.age,
            "workclass": features.workclass,
            "education-num": features.education_num,
            "marital-status": features.marital_status,
            "occupation": features.occupation,
            "relationship": features.relationship,
            "race": features.race,
            "sex": features.sex,
            "capital-gain": features.capital_gain,
            "capital-loss": features.capital_loss,
            "hours-per-week": features.hours_per_week,
            "native-country": features.native_country,
        }
        return predict(model, preprocessor, data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {exc}")
