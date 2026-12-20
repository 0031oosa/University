"""Периодическая проверка дрейфа: вызывает GET /monitoring/drift и сохраняет отчёт.

python -m service.drift_job --url http://localhost:8000 --window 1000 --out reports/monitoring
python -m service.drift_job --every 900      # бесконечный цикл (сервис drift-job в docker-compose)
Код выхода 2, если сработало условие переобучения (удобно для cron/CI).
"""
import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path


def check(url: str, window: int, out: Path | None) -> dict:
    with urllib.request.urlopen(f"{url}/monitoring/drift?window={window}", timeout=60) as r:
        report = json.load(r)
    report["checked_at"] = datetime.now().isoformat(timespec="seconds")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"drift_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{report['checked_at']}] status={report['status']} reasons={report.get('reasons')}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--every", type=int, default=0, help="период в секундах; 0 = один раз")
    a = ap.parse_args()
    while True:
        try:
            rep = check(a.url, a.window, a.out)
        except Exception as exc:  # сервис недоступен — пробуем на следующем цикле
            print(f"drift check failed: {exc}", flush=True)
            rep = {}
        if not a.every:
            sys.exit(2 if rep.get("status") == "retrain" else 0)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
