"""Пункт 8: переобучение по обратной связи и обновление модели (champion / challenger).

Шаги:
  1. Сбор обратной связи: logs/feedback.jsonl (факт) + logs/predictions.jsonl (признаки)
     -> data/feedback/feedback.csv; новая версия данных фиксируется в DVC (`dvc add`).
  2. Проверка условий переобучения (params.yaml: monitoring) — по отчёту дрейфа сервиса,
     числу новых меток и возрасту модели. --force пропускает проверку.
  3. `dvc repro`: prepare -> train -> evaluate. Новая модель регистрируется в MLflow
     как очередная версия с алиасом `challenger`.
  4. Сравнение challenger и текущего champion на одной и той же отложенной выборке
     (тест без клиентов из обратной связи); правило продвижения — params.yaml: promotion.
  5. Продвижение: алиас `champion` переносится на новую версию (откат — перенос обратно),
     сервис перечитывает модель (POST /admin/reload) или выкатывается новый образ.

python -m churn.retrain --drift-report reports/monitoring/drift_phase2_drift.json [--reload-url URL] [--force]
"""
import argparse
import json
import subprocess
import urllib.request
from datetime import datetime, timezone

import mlflow
import pandas as pd

from . import metrics as M
from .config import ROOT, load_params, read_json, write_json
from .features import ID_COL, RAW_FEATURES, TARGET
from .tracking import get_alias_version, setup

LOGS = ROOT / "logs"


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def collect_feedback(p: dict) -> tuple[pd.DataFrame, int]:
    fb_path, pred_path = LOGS / "feedback.jsonl", LOGS / "predictions.jsonl"
    if not fb_path.exists():
        return pd.DataFrame(), 0
    fb = pd.read_json(fb_path, lines=True).drop_duplicates(ID_COL, keep="last")
    pred = pd.read_json(pred_path, lines=True).dropna(subset=[ID_COL]).drop_duplicates(ID_COL, keep="last")
    feats = pd.json_normalize(pred["features"].tolist())
    feats[ID_COL] = pred[ID_COL].values
    new = fb.merge(feats, on=ID_COL, how="inner").rename(columns={"churn": TARGET, "ts": "feedback_ts"})
    new = new[[ID_COL, *RAW_FEATURES, TARGET, "feedback_ts"]]

    out = ROOT / p["data"]["feedback_path"]
    old = pd.read_csv(out) if out.exists() and out.stat().st_size else pd.DataFrame(columns=new.columns)
    merged = pd.concat([old, new], ignore_index=True).drop_duplicates(ID_COL, keep="last")
    added = len(merged) - len(old)
    merged.to_csv(out, index=False)
    return merged, added


def should_retrain(p: dict, drift_report: dict | None, n_new: int, champion_age_days: float | None) -> list[str]:
    cfg = p["monitoring"]
    reasons = []
    if drift_report and drift_report.get("status") == "retrain":
        reasons += [f"мониторинг: {r}" for r in drift_report["reasons"]]
    if n_new >= cfg["min_feedback"]:
        reasons.append(f"накоплено {n_new} новых размеченных примеров (порог {cfg['min_feedback']})")
    if champion_age_days is not None and champion_age_days > cfg["max_model_age_days"]:
        reasons.append(f"модели {champion_age_days:.0f} дней (> {cfg['max_model_age_days']})")
    return reasons


def evaluate_version(client, name: str, version, test: pd.DataFrame) -> dict:
    mv = client.get_model_version(name, str(version))
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    thr = float(mv.tags["threshold"])
    y = test[TARGET].map({"No": 0, "Yes": 1})
    proba = model.predict_proba(test[RAW_FEATURES])[:, 1]
    return {"version": str(version), "threshold": thr, **{k: round(v, 4) for k, v in M.compute(y, proba, thr).items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drift-report", default=None, help="JSON-отчёт /monitoring/drift")
    ap.add_argument("--reload-url", default=None, help="URL сервиса для POST /admin/reload после продвижения")
    ap.add_argument("--force", action="store_true", help="переобучить без проверки условий")
    a = ap.parse_args()

    p = load_params()
    client = setup(p)
    name = p["mlflow"]["registered_model"]
    report = {"started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # 1. обратная связь -> новая версия данных
    feedback, added = collect_feedback(p)
    report["feedback_total"], report["feedback_added"] = len(feedback), added
    print(f"обратная связь: всего {len(feedback)}, новых {added}")

    # 2. условия переобучения
    champ = get_alias_version(client, name, "champion")
    age = (datetime.now(timezone.utc).timestamp() * 1000 - champ.creation_timestamp) / 86_400_000 if champ else None
    drift = json.loads(open(a.drift_report, encoding="utf-8").read()) if a.drift_report else None
    reasons = should_retrain(p, drift, added, age)
    report["triggers"] = reasons or (["--force"] if a.force else [])
    if not reasons and not a.force:
        print("условия переобучения не выполнены — модель остаётся прежней")
        report["decision"] = "skip"
        write_json(report, ROOT / "reports" / "retrain_report.json")
        return
    print("причины переобучения:\n  - " + "\n  - ".join(report["triggers"]))

    # 3. новая версия данных + перезапуск пайплайна
    sh("dvc", "add", "-q", p["data"]["feedback_path"])
    sh("dvc", "repro")
    meta = read_json(ROOT / "models/model_meta.json")
    challenger = meta["model_version"]

    # 4. challenger vs champion на одинаковой отложенной выборке
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    res_new = evaluate_version(client, name, challenger, test)
    res_old = evaluate_version(client, name, champ.version, test) if champ else None
    pr = p["promotion"]
    promote = res_old is None or (res_new["f1"] - res_old["f1"] >= pr["min_f1_gain"]
                                  and res_old["roc_auc"] - res_new["roc_auc"] <= pr["max_auc_drop"])
    report.update(comparison_set={"rows": len(test), "description": "тест ДЗ1 без клиентов из обратной связи"},
                  champion=res_old, challenger=res_new,
                  rule=f"F1 >= champion + {pr['min_f1_gain']} и падение ROC-AUC <= {pr['max_auc_drop']}")

    # 5. продвижение / отказ
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if promote:
        client.set_registered_model_alias(name, "champion", challenger)
        client.set_model_version_tag(name, challenger, "promoted_at", ts)
        if champ:
            client.set_registered_model_alias(name, "previous-champion", champ.version)
            client.set_model_version_tag(name, champ.version, "replaced_by", challenger)
        report["decision"] = f"promoted: v{champ.version if champ else '-'} -> v{challenger}"
        if a.reload_url:
            with urllib.request.urlopen(urllib.request.Request(f"{a.reload_url}/admin/reload", method="POST")) as r:
                report["service_reload"] = json.load(r)
    else:
        client.set_model_version_tag(name, challenger, "rejected_at", ts)
        report["decision"] = f"rejected: champion v{champ.version} остаётся"
    report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(report, ROOT / "reports" / "retrain_report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
