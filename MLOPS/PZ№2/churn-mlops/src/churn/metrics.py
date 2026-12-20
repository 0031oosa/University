import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def compute(y_true, proba, threshold=0.5) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {"f1": f1_score(y_true, pred), "roc_auc": roc_auc_score(y_true, proba),
            "precision": precision_score(y_true, pred, zero_division=0), "recall": recall_score(y_true, pred),
            "pr_auc": average_precision_score(y_true, proba)}


def best_threshold(y_true, proba) -> tuple[float, float]:
    """Порог по максимуму F1 (так же, как в ДЗ1)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    i = int(f1.argmax())
    return float(thr[i]), float(f1[i])


def bootstrap_ci(y_true, proba, threshold, n_iter=1000, seed=42) -> dict:
    """95% доверительные интервалы метрик на тесте (бутстреп по объектам)."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    vals = {k: [] for k in ("f1", "roc_auc", "precision", "recall", "pr_auc")}
    for _ in range(n_iter):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        for k, v in compute(y_true[idx], proba[idx], threshold).items():
            vals[k].append(v)
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in vals.items()}
