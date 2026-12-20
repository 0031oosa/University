"""DVC-стадия evaluate (пункт 2): финальные метрики на отложенном тесте.

* метрики при пороге модели + 95% бутстреп-интервалы -> reports/metrics.json (dvc metrics);
* сравнение с метриками ДЗ1 из model_card -> reports/hw1_comparison.json;
* кривые и матрица ошибок -> reports/plots/*.csv (dvc plots) и reports/figures/*.png;
* метрики дописываются в тот же MLflow-запуск, что и обучение.
"""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_curve

from . import metrics as M
from .config import ROOT, load_params, read_json, write_json
from .features import RAW_FEATURES, TARGET
from .tracking import setup

REPORTS = ROOT / "reports"


def main():
    p = load_params()
    model = joblib.load(ROOT / "models/model.joblib")
    meta = read_json(ROOT / "models/model_meta.json")
    thr = meta["threshold"]
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    y = test[TARGET].map({"No": 0, "Yes": 1}).to_numpy()
    proba = model.predict_proba(test[RAW_FEATURES])[:, 1]
    pred = (proba >= thr).astype(int)

    test_m = {k: round(v, 4) for k, v in M.compute(y, proba, thr).items()}
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    result = {"threshold": thr, "n_test": int(len(y)), **test_m,
              "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
              "ci95": M.bootstrap_ci(y, proba, thr, p["train"]["bootstrap_iters"]),
              "cv": meta["cv_metrics"]}
    write_json(result, REPORTS / "metrics.json")

    hw1 = read_json(ROOT / "references/hw1/model_card.json")["test_metrics"]
    cmp = {k: {"hw1": round(hw1[name], 4), "current": test_m[k], "diff": round(test_m[k] - hw1[name], 4)}
           for k, name in [("f1", "F1"), ("roc_auc", "ROC-AUC"), ("precision", "Precision"), ("recall", "Recall")]}
    write_json(cmp, REPORTS / "hw1_comparison.json")

    # данные для `dvc plots`
    plots = REPORTS / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y, proba)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(plots / "roc.csv", index=False)
    prec, rec, _ = precision_recall_curve(y, proba)
    pd.DataFrame({"recall": rec, "precision": prec}).to_csv(plots / "pr.csv", index=False)
    pd.DataFrame({"actual": y, "predicted": pred}).to_csv(plots / "confusion.csv", index=False)

    figs = REPORTS / "figures"
    figs.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["остался", "ушёл"], cmap="Blues",
                                            colorbar=False, ax=ax[0])
    ax[0].set_title(f"Матрица ошибок (порог {thr:.3f})")
    ax[1].plot(fpr, tpr, color="#257de0", lw=2, label=f"ROC-AUC = {test_m['roc_auc']:.3f}")
    ax[1].plot([0, 1], [0, 1], "--", color="#999", lw=1)
    ax[1].set(xlabel="FPR", ylabel="TPR", title="ROC-кривая на тесте")
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figs / "test_evaluation.png", dpi=120)

    if os.environ.get("CHURN_NO_MLFLOW") != "1" and meta.get("mlflow_run_id"):
        setup(p)
        with mlflow.start_run(run_id=meta["mlflow_run_id"]):
            mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
            mlflow.log_artifact(str(REPORTS / "metrics.json"))
            mlflow.log_artifact(str(figs / "test_evaluation.png"))
    print(result)


if __name__ == "__main__":
    main()
