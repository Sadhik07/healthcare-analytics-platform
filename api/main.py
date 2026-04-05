from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from config import READMISSION_MODEL_PATH, COST_MODEL_PATH
from feature_engineering import build_features

app = FastAPI(title="Healthcare Analytics API", version="0.1.0")

readmission_model = joblib.load(READMISSION_MODEL_PATH) if READMISSION_MODEL_PATH.exists() else None
cost_model = joblib.load(COST_MODEL_PATH) if COST_MODEL_PATH.exists() else None

class PatientRecord(BaseModel):
    age: int
    gender: str
    specialty: str
    payer_type: str
    ambulatory_visits_last_12m: int
    prior_admissions_last_12m: int
    chronic_conditions: int
    length_of_stay_days: int
    lab_abnormality_score: float
    missed_followups_last_6m: int

@app.get("/")
def root():
    return {"message": "Healthcare Analytics API is running"}

@app.post("/predict")
def predict(record: PatientRecord):
    if readmission_model is None or cost_model is None:
        return {"error": "Models not found. Run python src/train_models.py first."}

    df = pd.DataFrame([record.model_dump()])
    X = build_features(df)

    readmission_probability = float(readmission_model.predict_proba(X)[0, 1])
    predicted_cost = float(cost_model.predict(X)[0])

    return {
        "readmission_probability": round(readmission_probability, 4),
        "predicted_total_cost": round(predicted_cost, 2),
    }
