"""Пункт 6: REST-сервис модели оттока (FastAPI).

Источник модели (переменная MODEL_SOURCE):
  file     — models/model.joblib + model_meta.json + reference_profile.json (по умолчанию, Docker);
  registry — MLflow Model Registry, версия с алиасом MODEL_ALIAS (champion) модели MODEL_NAME.

Эндпоинты: POST /predict, POST /feedback, GET /monitoring/drift, POST /admin/reload,
GET /health, GET /model, GET /metrics (Prometheus). Документация: /docs.
"""
import json
import os
import threading
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from churn.drift import compute_drift, retrain_decision
from churn.features import RAW_FEATURES
from service import monitoring as mon
from service.schemas import FeedbackRequest, PredictRequest, PredictResponse

ROOT = Path(os.environ.get("CHURN_ROOT", Path(__file__).resolve().parents[1]))
CONFIG = yaml.safe_load((ROOT / os.environ.get("CONFIG_PATH", "params.yaml")).read_text(encoding="utf-8"))
MON_CFG = CONFIG["monitoring"]


class ModelHolder:
    def __init__(self):
        self.lock = threading.Lock()
        self.load()

    def load(self):
        source = os.environ.get("MODEL_SOURCE", "file")
        if source == "registry":
            import mlflow
            from mlflow import MlflowClient
            name = os.environ.get("MODEL_NAME", "churn-model")
            alias = os.environ.get("MODEL_ALIAS", "champion")
            client = MlflowClient()
            mv = client.get_model_version_by_alias(name, alias)
            model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
            profile = json.loads(Path(mlflow.artifacts.download_artifacts(
                run_id=mv.run_id, artifact_path="reference_profile.json")).read_text(encoding="utf-8"))
            meta = {"model_version": str(mv.version), "threshold": float(mv.tags["threshold"]),
                    "mlflow_run_id": mv.run_id, "alias": alias}
        else:
            models = ROOT / os.environ.get("MODEL_DIR", "models")
            model = joblib.load(models / "model.joblib")
            meta = json.loads((models / "model_meta.json").read_text(encoding="utf-8"))
            profile = json.loads((models / "reference_profile.json").read_text(encoding="utf-8"))
        meta.setdefault("model_version", "local")
        meta["source"] = source
        with self.lock:
            self.model, self.meta, self.profile = model, meta, profile
            self.threshold = float(meta["threshold"])
            self.version = str(meta["model_version"])
        mon.MODEL_INFO.clear()
        mon.MODEL_INFO.labels(self.version, meta.get("model_type", "RandomForest"), source).set(1)


app = FastAPI(title="Churn prediction service", version="1.0.0",
              description="Прогноз оттока клиентов Telco (модель ДЗ1, RandomForest)")
holder = ModelHolder()


@app.middleware("http")
async def observe(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = route.path if route else "unmatched"
        elapsed = time.perf_counter() - start
        if path != "/metrics":
            mon.REQUESTS.labels(request.method, path, str(status)).inc()
            mon.LATENCY.labels(path).observe(elapsed)
            mon.append_jsonl(mon.REQUEST_LOG, [{"ts": mon.now(), "method": request.method, "path": path,
                                                "status": status, "latency_ms": round(elapsed * 1000, 2)}])


@app.get("/health")
def health():
    return {"status": "ok", "model_version": holder.version}


@app.get("/model")
def model_info():
    return holder.meta


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    request_id = uuid.uuid4().hex
    df = pd.DataFrame([c.model_dump() for c in req.customers])
    try:
        with holder.lock:
            model, thr, version = holder.model, holder.threshold, holder.version
        proba = model.predict_proba(df[RAW_FEATURES])[:, 1]
    except Exception as exc:  # ошибка модели -> 500 и отдельный счётчик
        mon.MODEL_ERRORS.inc()
        raise HTTPException(status_code=500, detail=f"model error: {exc}") from exc
    pred = proba >= thr
    ts = mon.now()
    preds, logs = [], []
    for rec, p, y in zip(req.customers, proba, pred):
        mon.PREDICTIONS.labels("churn" if y else "stay").inc()
        mon.PROBA.observe(float(p))
        preds.append({"customerID": rec.customerID, "churn_probability": round(float(p), 4), "churn": bool(y)})
        logs.append({"ts": ts, "request_id": request_id, "model_version": version, "threshold": thr,
                     "customerID": rec.customerID, "features": rec.model_dump(exclude={"customerID"}),
                     "churn_probability": round(float(p), 6), "churn": bool(y)})
    mon.append_jsonl(mon.PREDICTION_LOG, logs)
    return {"request_id": request_id, "model_version": version, "threshold": thr, "predictions": preds}


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    """Фактический исход по клиенту (ушёл / остался) — основа для оценки качества и переобучения."""
    ts = mon.now()
    mon.append_jsonl(mon.FEEDBACK_LOG, [{"ts": ts, "customerID": i.customerID, "churn": i.churn} for i in req.items])
    for i in req.items:
        mon.FEEDBACK.labels(i.churn).inc()
    return {"accepted": len(req.items)}


@app.get("/monitoring/drift")
def drift(window: int = Query(1000, ge=10, le=100_000)):
    """Дрейф признаков (PSI) и прогнозов в последних `window` предсказаниях + решение о переобучении."""
    logs = mon.tail_jsonl(mon.PREDICTION_LOG, window)
    if not logs:
        mon.DRIFT_STATUS.set(-1)
        return {"status": "insufficient_data", "n_window": 0}
    cur = pd.DataFrame([r["features"] for r in logs])
    proba = np.array([r["churn_probability"] for r in logs])
    pred_rate = float(np.mean([r["churn"] for r in logs]))
    drift_df = compute_drift(holder.profile, cur)
    quality = feedback_quality(logs)
    decision = retrain_decision(drift_df, MON_CFG, pred_rate, holder.profile.get("pred_positive_rate"),
                                len(cur), quality.get("f1"), quality.get("n", 0))
    for row in drift_df.itertuples():
        mon.FEATURE_PSI.labels(row.feature).set(row.psi)
    mon.PRED_RATE.set(pred_rate)
    mon.DRIFT_STATUS.set({"ok": 0, "warning": 1, "retrain": 2}.get(decision["status"], -1))
    return {"n_window": len(cur), "model_version": holder.version, **decision,
            "pred_positive_rate": round(pred_rate, 4),
            "reference_pred_positive_rate": holder.profile.get("pred_positive_rate"),
            "proba_mean": round(float(proba.mean()), 4), "feedback_quality": quality,
            "psi": {r.feature: round(r.psi, 4) for r in drift_df.itertuples()}}


def feedback_quality(pred_logs: list[dict]) -> dict:
    """F1 модели на клиентах из окна, по которым уже пришёл фактический исход."""
    fb = mon.tail_jsonl(mon.FEEDBACK_LOG, 100_000)
    if not fb:
        return {"n": 0}
    truth = {r["customerID"]: r["churn"] == "Yes" for r in fb}
    pairs = [(truth[r["customerID"]], r["churn"]) for r in pred_logs if r.get("customerID") in truth]
    if len(pairs) < 20:
        return {"n": len(pairs)}
    from sklearn.metrics import f1_score, precision_score, recall_score
    y, p = zip(*pairs)
    return {"n": len(pairs), "f1": round(f1_score(y, p), 4), "precision": round(precision_score(y, p), 4),
            "recall": round(recall_score(y, p), 4)}


@app.post("/admin/reload")
def reload_model():
    """Перечитать модель (после смены алиаса champion в реестре или нового артефакта)."""
    old = holder.version
    holder.load()
    return {"previous_version": old, "model_version": holder.version}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
