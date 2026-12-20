"""Пункт 4: экспериментирование и логирование в MLflow.

Каждая конфигурация (алгоритм, гиперпараметры, ресэмплинг) — отдельный дочерний run
внутри родительского запуска серии. Для каждого run логируются параметры, CV-метрики
(5-fold, out-of-fold прогнозы, порог по максимуму F1), время обучения, PR-кривая.
Выбор лучшей конфигурации — только по CV, тестовая выборка здесь не используется.

Запуск:  python -m churn.experiments            # все конфигурации
         python -m churn.experiments --only RF  # только конфигурации с именем, содержащим "RF"
Просмотр: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import copy
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import metrics as M
from .config import ROOT, load_params
from .features import RAW_FEATURES, TARGET, build_pipeline
from .tracking import setup
from .train import flat

EXPERIMENT = "churn-experiments"

# Конфигурации: (имя, переопределения модели, переопределения ресэмплинга)
CONFIGS = [
    ("LogReg_no_resampling", {"type": "LogReg", "C": 1.0}, {"enabled": False}),
    ("LogReg_C1", {"type": "LogReg", "C": 1.0}, {}),
    ("LogReg_C0.0013_hw1", {"type": "LogReg", "C": 0.0013}, {"aug_ratio": 1.5}),
    ("RF_default", {"type": "RandomForest", "n_estimators": 300, "random_state": 42}, {}),
    ("RF_hw1_tuned", None, {}),                                       # = params.yaml (модель ДЗ1)
    ("RF_hw1_aug0.5", None, {"aug_ratio": 0.5}),
    ("RF_hw1_aug1.5", None, {"aug_ratio": 1.5}),
    ("RF_hw1_no_resampling_balanced", {"class_weight": "balanced_subsample"}, {"enabled": False}),
    ("RF_deeper", {"max_depth": 16, "min_samples_leaf": 5, "n_estimators": 400}, {}),
    ("GB_default", {"type": "GradBoosting", "random_state": 42}, {}),
    ("GB_hw1_tuned", {"type": "GradBoosting", "learning_rate": 0.0173, "max_iter": 487, "max_leaf_nodes": 9,
                      "min_samples_leaf": 15, "l2_regularization": 0.0367, "random_state": 42}, {}),
]


def model_cfg(base: dict, override: dict | None) -> dict:
    if override is None:
        return copy.deepcopy(base)
    if "type" in override and override["type"] != base["type"]:
        return dict(override)
    return {**base, **override}


def run_config(p: dict, name: str, mcfg: dict, rcfg: dict, X, y, cv) -> dict:
    params = copy.deepcopy(p)
    params["model"] = mcfg
    params["resampling"] = {**p["resampling"], **rcfg}
    with mlflow.start_run(run_name=name, nested=True):
        mlflow.set_tags({"config": name, "algorithm": mcfg["type"]})
        mlflow.log_params(flat({"model": mcfg, "resampling": params["resampling"]}))
        t0 = time.perf_counter()
        oof = cross_val_predict(build_pipeline(params), X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        fit_time = time.perf_counter() - t0
        thr, _ = M.best_threshold(y, oof)
        m_thr = M.compute(y, oof, thr)
        m_05 = M.compute(y, oof, 0.5)
        mlflow.log_param("threshold", round(thr, 4))
        mlflow.log_metrics({**{f"cv_{k}": v for k, v in m_thr.items()},
                            "cv_f1_at_0.5": m_05["f1"], "cv_time_sec": fit_time})
        prec, rec, _ = precision_recall_curve(y, oof)
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.plot(rec, prec, color="#257de0", lw=2)
        ax.set(xlabel="Recall", ylabel="Precision", title=f"{name}\nPR-AUC={m_thr['pr_auc']:.3f}")
        fig.tight_layout()
        mlflow.log_figure(fig, "pr_curve.png")
        plt.close(fig)
    return {"config": name, "algorithm": mcfg["type"], "threshold": round(thr, 4),
            **{k: round(v, 4) for k, v in m_thr.items()}, "f1_at_0.5": round(m_05["f1"], 4),
            "time_sec": round(fit_time, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="подстрока имени конфигурации")
    args = ap.parse_args()

    p = load_params()
    setup(p, EXPERIMENT)
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    X, y = train[RAW_FEATURES], train[TARGET].map({"No": 0, "Yes": 1})
    cv = StratifiedKFold(n_splits=p["train"]["cv_folds"], shuffle=True, random_state=p["data"]["random_state"])

    configs = [c for c in CONFIGS if args.only is None or args.only in c[0]]
    rows = []
    with mlflow.start_run(run_name="series-" + time.strftime("%Y%m%d-%H%M%S")) as parent:
        mlflow.set_tag("type", "experiment-series")
        for name, mo, ro in configs:
            rows.append(run_config(p, name, model_cfg(p["model"], mo), ro, X, y, cv))
            print(f"{name:32s} F1={rows[-1]['f1']:.4f}  ROC-AUC={rows[-1]['roc_auc']:.4f}")
        table = pd.DataFrame(rows).sort_values(["f1", "roc_auc"], ascending=False)
        out = ROOT / "reports" / "experiments.csv"
        table.to_csv(out, index=False)
        mlflow.log_artifact(str(out))
        best = table.iloc[0]
        mlflow.set_tags({"best_config": best["config"], "best_cv_f1": best["f1"]})
    print("\n", table.to_string(index=False))
    print(f"\nЛучшая по CV F1: {best['config']} (parent run {parent.info.run_id})")


if __name__ == "__main__":
    main()
