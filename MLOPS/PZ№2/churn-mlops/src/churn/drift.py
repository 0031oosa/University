"""Дрейф данных: эталонный профиль обучающей выборки и PSI (Population Stability Index).

PSI = sum((p_cur - p_ref) * ln(p_cur / p_ref)) по бинам (числовые — децили эталона,
категориальные — значения). Общепринятая шкала: < 0.1 стабильно, 0.1–0.2 умеренный сдвиг,
> 0.2 значимый дрейф.
"""
import numpy as np
import pandas as pd

from .features import CAT_COLS, NUM_COLS, clean_features

EPS = 1e-4


def build_profile(raw: pd.DataFrame, proba: np.ndarray | None = None, threshold: float | None = None,
                  n_bins: int = 10) -> dict:
    X = clean_features(raw)
    prof = {"n": int(len(X)), "numeric": {}, "categorical": {}}
    for col in NUM_COLS:
        edges = np.unique(np.quantile(X[col], np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts = np.histogram(X[col], bins=edges)[0]
        prof["numeric"][col] = {"edges": edges.tolist(), "dist": (counts / counts.sum()).tolist(),
                                "mean": float(X[col].mean()), "std": float(X[col].std())}
    for col in CAT_COLS:
        prof["categorical"][col] = X[col].astype(str).value_counts(normalize=True).to_dict()
    if proba is not None:
        prof["pred_positive_rate"] = float((proba >= threshold).mean())
        prof["proba_mean"] = float(np.mean(proba))
    return prof


def _psi(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(ref, EPS, None)
    cur = np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def compute_drift(profile: dict, raw: pd.DataFrame) -> pd.DataFrame:
    X = clean_features(raw)
    rows = []
    for col, p in profile["numeric"].items():
        edges = np.array(p["edges"], dtype=float)
        cur = np.histogram(X[col].astype(float), bins=edges)[0] / len(X)
        rows.append({"feature": col, "type": "numeric", "psi": _psi(np.array(p["dist"]), cur),
                     "ref_mean": p["mean"], "cur_mean": float(X[col].mean())})
    for col, ref_dist in profile["categorical"].items():
        cur_dist = X[col].astype(str).value_counts(normalize=True).to_dict()
        cats = sorted(set(ref_dist) | set(cur_dist))
        rows.append({"feature": col, "type": "categorical",
                     "psi": _psi(np.array([ref_dist.get(c, 0) for c in cats]),
                                 np.array([cur_dist.get(c, 0) for c in cats])),
                     "ref_mean": None, "cur_mean": None})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def retrain_decision(drift: pd.DataFrame, cfg: dict, pred_rate: float | None, ref_rate: float | None,
                     n_window: int, feedback_f1: float | None = None, n_feedback: int = 0) -> dict:
    """Правила из params.yaml -> решение: ok / warning / retrain, с причинами."""
    reasons, warnings = [], []
    if n_window < cfg["min_window"]:
        return {"status": "insufficient_data", "reasons": [f"окно {n_window} < {cfg['min_window']} запросов"],
                "warnings": []}
    drifted = drift.loc[drift["psi"] > cfg["psi_alert"], "feature"].tolist()
    key_drifted = [f for f in drifted if f in cfg["key_features"]]
    moderate = drift.loc[drift["psi"].between(cfg["psi_warning"], cfg["psi_alert"]), "feature"].tolist()
    if len(drifted) >= cfg["min_drifted_features"]:
        reasons.append(f"дрейф {len(drifted)} признаков (PSI > {cfg['psi_alert']}): {drifted}")
    elif key_drifted:
        reasons.append(f"дрейф ключевых признаков: {key_drifted}")
    elif drifted:
        warnings.append(f"дрейф отдельных признаков: {drifted}")
    if moderate:
        warnings.append(f"умеренный сдвиг (PSI {cfg['psi_warning']}–{cfg['psi_alert']}): {moderate}")
    if pred_rate is not None and ref_rate is not None and abs(pred_rate - ref_rate) > cfg["pred_rate_delta"]:
        reasons.append(f"доля прогнозов 'уйдёт' {pred_rate:.1%} vs эталон {ref_rate:.1%}")
    if feedback_f1 is not None and n_feedback >= cfg["min_feedback"] and feedback_f1 < cfg["f1_min"]:
        reasons.append(f"F1 на обратной связи {feedback_f1:.3f} < {cfg['f1_min']} (n={n_feedback})")
    status = "retrain" if reasons else ("warning" if warnings else "ok")
    return {"status": status, "reasons": reasons, "warnings": warnings}
