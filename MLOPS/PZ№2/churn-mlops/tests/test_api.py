"""Тесты сервиса: python -m pytest -q"""
import os
import tempfile

os.environ["LOG_DIR"] = tempfile.mkdtemp()

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from service.app import ROOT, app  # noqa: E402

client = TestClient(app)
EXAMPLE = {"customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
           "Dependents": "No", "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
           "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
           "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
           "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
           "TotalCharges": 29.85}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_single():
    r = client.post("/predict", json={"customers": [EXAMPLE]})
    assert r.status_code == 200
    p = r.json()["predictions"][0]
    assert 0 <= p["churn_probability"] <= 1 and isinstance(p["churn"], bool)


def test_new_customer_without_total_charges():
    rec = {**EXAMPLE, "tenure": 0, "TotalCharges": None}
    assert client.post("/predict", json={"customers": [rec]}).status_code == 200


@pytest.mark.parametrize("field,value", [("Contract", "Weekly"), ("tenure", -5), ("MonthlyCharges", "abc")])
def test_validation_error(field, value):
    assert client.post("/predict", json={"customers": [{**EXAMPLE, field: value}]}).status_code == 422


def test_service_matches_offline_model():
    """Сервис возвращает те же вероятности, что и модель на тестовой выборке офлайн."""
    import joblib
    from churn.features import RAW_FEATURES
    test = pd.read_csv(ROOT / "data/processed/test.csv").head(50)
    recs = test.drop(columns="Churn").assign(TotalCharges=pd.to_numeric(test["TotalCharges"], errors="coerce"))
    recs = recs.astype(object).where(recs.notna(), None).to_dict("records")
    r = client.post("/predict", json={"customers": recs})
    online = [p["churn_probability"] for p in r.json()["predictions"]]
    offline = joblib.load(ROOT / "models/model.joblib").predict_proba(test[RAW_FEATURES])[:, 1]
    assert max(abs(a - b) for a, b in zip(online, offline)) < 1e-3


def test_feedback_and_metrics():
    assert client.post("/feedback", json={"items": [{"customerID": "7590-VHVEG", "churn": "No"}]}).json() == {"accepted": 1}
    body = client.get("/metrics").text
    assert "churn_http_requests_total" in body and "churn_predictions_total" in body


def test_drift_endpoint():
    r = client.get("/monitoring/drift", params={"window": 100})
    assert r.status_code == 200 and "status" in r.json()
