import json
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import RAW_COLUMNS

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
METRICS_PATH = MODEL_PATH.with_name("metrics.json")
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))

model = joblib.load(MODEL_PATH)
model_info = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}

app = FastAPI(title="Loan approval model", version="1.0.0")


class LoanApplication(BaseModel):
    no_of_dependents: int = Field(0, ge=0, le=20)
    education: Literal["Graduate", "Not Graduate"]
    self_employed: Literal["Yes", "No"]
    income_annum: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    loan_term: int = Field(ge=1, le=40)
    cibil_score: int = Field(ge=300, le=900)
    residential_assets_value: float = Field(0, ge=0)
    commercial_assets_value: float = Field(0, ge=0)
    luxury_assets_value: float = Field(0, ge=0)
    bank_asset_value: float = Field(0, ge=0)


class Prediction(BaseModel):
    loan_status: Literal["Approved", "Rejected"]
    approval_probability: float


def _predict(applications: list[LoanApplication]) -> list[Prediction]:
    df = pd.DataFrame([a.model_dump() for a in applications], columns=RAW_COLUMNS)
    proba = model.predict_proba(df)[:, 1]
    return [
        Prediction(loan_status="Approved" if p >= THRESHOLD else "Rejected", approval_probability=round(float(p), 4))
        for p in proba
    ]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def get_model_info() -> dict:
    return model_info


@app.post("/predict", response_model=Prediction)
def predict(application: LoanApplication) -> Prediction:
    return _predict([application])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(applications: list[LoanApplication]) -> list[Prediction]:
    return _predict(applications) if applications else []
