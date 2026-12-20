"""Очистка признаков, аугментация и сборка пайплайна модели (логика ДЗ1, вынесенная в модуль).

Очистка встроена в сам пайплайн первым шагом, поэтому сохранённая модель
принимает «сырые» записи клиента в том же формате, что и исходный CSV/API.
"""
import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COL = "customerID"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", "tenure_group"]
RAW_FEATURES = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines",
                "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
                "MonthlyCharges", "TotalCharges"]
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]


def clean_features(df: pd.DataFrame, tenure_bins=TENURE_BINS, tenure_labels=TENURE_LABELS) -> pd.DataFrame:
    """Шаг 3 ДЗ1: типы, пропуски, избыточные категории, группы стажа."""
    out = df.drop(columns=[c for c in (ID_COL, TARGET) if c in df.columns]).copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out.loc[out["tenure"].eq(0), "TotalCharges"] = 0.0
    # для сервиса: пропуск у действующего клиента оцениваем как стаж * платёж
    miss = out["TotalCharges"].isna()
    out.loc[miss, "TotalCharges"] = out.loc[miss, "tenure"] * out.loc[miss, "MonthlyCharges"]
    out = out.replace({"No internet service": "No", "No phone service": "No"})
    out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes", "0": "No", "1": "Yes",
                                                     "No": "No", "Yes": "Yes"})
    # верхняя граница открыта, чтобы клиенты со стажем > 72 мес. в проде не давали NaN
    bins = list(tenure_bins[:-1]) + [np.inf]
    out["tenure_group"] = pd.cut(out["tenure"], bins=bins, labels=tenure_labels).astype(str)
    return out


def augment(X, y, ratio=1.0, noise=0.05, seed=42, n_num=len(NUM_COLS)):
    """Копии объектов минорного класса с гауссовым шумом в числовых (стандартизированных) признаках."""
    rng = np.random.default_rng(seed)
    minority = X[y == 1]
    idx = rng.integers(0, len(minority), int(len(minority) * ratio))
    extra = minority[idx].copy()
    extra[:, :n_num] += rng.normal(0, noise, (len(extra), n_num))
    return np.vstack([X, extra]), np.concatenate([y, np.ones(len(extra), dtype=y.dtype)])


def make_estimator(cfg: dict):
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "RandomForest":
        return RandomForestClassifier(n_jobs=-1, **cfg)
    if kind == "LogReg":
        cfg.pop("random_state", None)
        return LogisticRegression(max_iter=3000, **cfg)
    if kind == "GradBoosting":
        return HistGradientBoostingClassifier(**cfg)
    raise ValueError(f"Неизвестный тип модели: {kind}")


def build_pipeline(params: dict, model_cfg: dict | None = None) -> Pipeline:
    feats = params["features"]
    rs = params["resampling"]
    seed = params["data"]["random_state"]
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), feats["numeric"]),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    steps = [
        ("clean", FunctionTransformer(clean_features, kw_args={"tenure_bins": feats["tenure_bins"],
                                                               "tenure_labels": feats["tenure_labels"]})),
        ("prep", preprocess),
    ]
    if rs["enabled"]:
        steps += [
            ("aug", FunctionSampler(func=augment, kw_args={"ratio": rs["aug_ratio"], "noise": rs["aug_noise"],
                                                           "seed": seed})),
            ("under", RandomUnderSampler(random_state=seed)),
        ]
    steps.append(("model", make_estimator(model_cfg or params["model"])))
    return Pipeline(steps)
