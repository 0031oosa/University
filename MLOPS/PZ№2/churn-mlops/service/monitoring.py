"""Мониторинг сервиса: метрики Prometheus и журналы запросов/предсказаний (JSON Lines)."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram

LOG_DIR = Path(os.environ.get("LOG_DIR", "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
REQUEST_LOG = LOG_DIR / "requests.jsonl"
PREDICTION_LOG = LOG_DIR / "predictions.jsonl"
FEEDBACK_LOG = LOG_DIR / "feedback.jsonl"
_lock = threading.Lock()

REQUESTS = Counter("churn_http_requests_total", "HTTP-запросы", ["method", "path", "status"])
LATENCY = Histogram("churn_http_request_duration_seconds", "Время обработки запроса", ["path"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("churn_predictions_total", "Число предсказаний по классам", ["label"])
PROBA = Histogram("churn_prediction_probability", "Распределение вероятности оттока",
                  buckets=[i / 10 for i in range(1, 11)])
MODEL_ERRORS = Counter("churn_model_errors_total", "Ошибки при вызове модели")
FEEDBACK = Counter("churn_feedback_total", "Получено меток обратной связи", ["label"])
MODEL_INFO = Gauge("churn_model_info", "Загруженная модель", ["version", "model_type", "source"])
FEATURE_PSI = Gauge("churn_feature_psi", "PSI признака относительно обучающей выборки", ["feature"])
PRED_RATE = Gauge("churn_predicted_positive_rate", "Доля прогнозов 'уйдёт' в окне мониторинга")
DRIFT_STATUS = Gauge("churn_drift_status", "0 = ok, 1 = warning, 2 = retrain, -1 = мало данных")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append_jsonl(path: Path, records: list[dict]) -> None:
    with _lock, open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tail_jsonl(path: Path, n: int) -> list[dict]:
    if not path.exists():
        return []
    with _lock, open(path, encoding="utf-8") as f:
        lines = f.readlines()[-n:]
    return [json.loads(x) for x in lines]
