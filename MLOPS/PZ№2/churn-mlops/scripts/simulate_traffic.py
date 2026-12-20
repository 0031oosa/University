"""Имитация работы сервиса в «продакшене» для проверки мониторинга и переобучения.

Клиенты берутся из тестовой выборки (модель их не видела) и делятся пополам:
  фаза 1 «normal»  — первая половина, без изменений; по этим клиентам позже приходит
                      фактический исход (POST /feedback);
  фаза 2 «drift»   — вторая половина с искусственным сдвигом: приток новых клиентов
                      (стаж ×0.4), рост тарифов (MonthlyCharges ×1.25), больше помесячных
                      контрактов и оплаты Electronic check;
в обеих фазах ~3% запросов невалидные (проверка счётчика ошибок).
После каждой фазы вызывается /monitoring/drift, отчёты сохраняются в reports/monitoring/.

python scripts/simulate_traffic.py --url http://localhost:8000
"""
import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "monitoring"


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def to_records(df: pd.DataFrame) -> list[dict]:
    df = df.drop(columns=["Churn"]).copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").round(2)
    df["MonthlyCharges"] = df["MonthlyCharges"].round(2)
    return df.astype(object).where(df.notna(), None).to_dict("records")


def apply_drift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    d = df.copy()
    d["tenure"] = (d["tenure"] * 0.4).round().astype(int)
    d["MonthlyCharges"] = d["MonthlyCharges"] * 1.25
    d["TotalCharges"] = (d["tenure"] * d["MonthlyCharges"]).round(2)
    m = rng.random(len(d)) < 0.5
    d.loc[m, "Contract"] = "Month-to-month"
    m = rng.random(len(d)) < 0.4
    d.loc[m, "PaymentMethod"] = "Electronic check"
    return d


def send_phase(url, records, rng, duration_s, invalid_share=0.03):
    i, sent, statuses = 0, 0, {}
    pause = duration_s / max(1, len(records) / 3)
    while i < len(records):
        if rng.random() < invalid_share:   # битый запрос: неизвестная категория или пропущенное поле
            bad = dict(records[i])
            if rng.random() < 0.5:
                bad["Contract"] = "Weekly"
            else:
                bad.pop("tenure")
            code, _ = post(f"{url}/predict", {"customers": [bad]})
        else:
            batch = records[i:i + int(rng.integers(1, 6))]   # пакеты от 1 до 5 клиентов
            code, _ = post(f"{url}/predict", {"customers": batch})
            i += len(batch)
            sent += len(batch)
        statuses[code] = statuses.get(code, 0) + 1
        time.sleep(pause * rng.uniform(0.3, 1.7))
    return sent, statuses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--duration", type=float, default=45, help="длительность каждой фазы, сек")
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    random.seed(7)
    OUT.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(ROOT / "data/processed/test.csv").sample(frac=1, random_state=7).reset_index(drop=True)
    half = len(test) // 2
    normal, drifted = test.iloc[:half], apply_drift(test.iloc[half:], rng)

    summary = {}
    sent, st = send_phase(a.url, to_records(normal), rng, a.duration)
    rep = get(f"{a.url}/monitoring/drift?window={sent}")
    (OUT / "drift_phase1_normal.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["phase1_normal"] = {"customers": sent, "http_statuses": st, "drift_status": rep["status"]}
    print("phase 1:", summary["phase1_normal"], rep["reasons"], rep["warnings"])

    # фактический исход по клиентам первой фазы стал известен (например, через месяц)
    fb = [{"customerID": c, "churn": y} for c, y in zip(normal["customerID"], normal["Churn"])]
    for j in range(0, len(fb), 100):
        post(f"{a.url}/feedback", {"items": fb[j:j + 100]})
    rep = get(f"{a.url}/monitoring/drift?window={sent}")
    summary["phase1_feedback_quality"] = rep["feedback_quality"]
    print("feedback quality:", rep["feedback_quality"])

    sent2, st = send_phase(a.url, to_records(drifted), rng, a.duration)
    rep = get(f"{a.url}/monitoring/drift?window={sent2}")
    (OUT / "drift_phase2_drift.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["phase2_drift"] = {"customers": sent2, "http_statuses": st, "drift_status": rep["status"],
                               "reasons": rep["reasons"]}
    print("phase 2:", summary["phase2_drift"])
    (OUT / "simulation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                                  encoding="utf-8")


if __name__ == "__main__":
    main()
