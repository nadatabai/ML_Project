from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import os
from model_pipeline import load_model, predict

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="API de prédiction")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Modèle introuvable : {MODEL_PATH}")
model = load_model(MODEL_PATH)


class InputData(BaseModel):
    features: List[float]


@app.get("/")
def home():
    return {"message": "API en marche"}


@app.post("/predict")
def predict_route(data: InputData):
    try:
        result = int(predict(model, data.features))
        if result == 1:
            message = "Le client va quitter la banque (churn)"
        else:
            message = "Le client va rester"
        return {"prediction": result, "message": message}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {str(e)}")
