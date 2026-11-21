import numpy as np
import pandas as pd

ASSET_COLUMNS = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
RAW_NUMERIC = ["no_of_dependents", "income_annum", "loan_amount", "loan_term", "cibil_score", *ASSET_COLUMNS]
CATEGORICAL_FEATURES = ["education", "self_employed"]
RAW_COLUMNS = RAW_NUMERIC + CATEGORICAL_FEATURES

NUMERIC_FEATURES = RAW_NUMERIC + ["total_assets", "loan_to_income", "assets_to_loan", "payment_to_income"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in RAW_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    out = pd.DataFrame(index=df.index)
    for col in RAW_NUMERIC:
        out[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ASSET_COLUMNS:
        out[col] = out[col].mask(out[col] < 0)

    income = out["income_annum"].where(out["income_annum"] > 0)
    loan = out["loan_amount"].where(out["loan_amount"] > 0)
    term = out["loan_term"].where(out["loan_term"] > 0)

    out["total_assets"] = out[ASSET_COLUMNS].sum(axis=1, min_count=1)
    out["loan_to_income"] = out["loan_amount"] / income
    out["assets_to_loan"] = out["total_assets"] / loan
    out["payment_to_income"] = out["loan_amount"] / term / income

    for col in CATEGORICAL_FEATURES:
        values = df[col].astype(object)
        out[col] = values.where(values.notna(), np.nan)
        out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
