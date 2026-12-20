"""Пункт 1: проверка, что модель из пайплайна — это та же модель, что в ДЗ1.

Загружает исходный артефакт ДЗ1 (references/hw1/churn_model.joblib) и сравнивает его
прогнозы на тестовой выборке с моделью, обученной стадией `dvc repro`.
Запуск (на коммите с моделью v1, т.е. до переобучения):
    git checkout ce7225a && dvc checkout && python scripts/verify_hw1.py
"""
import __main__
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from churn.features import RAW_FEATURES, augment, clean_features  # noqa: E402

# в ДЗ1 функция augment была объявлена в ноутбуке (__main__), joblib ищет её там
__main__.augment = augment

hw1 = joblib.load(ROOT / "references/hw1/churn_model.joblib")
new = joblib.load(ROOT / "models/model.joblib")
test = pd.read_csv(ROOT / "data/processed/test.csv")

p_hw1 = hw1.predict_proba(clean_features(test))[:, 1]      # модель ДЗ1 ждёт очищенные данные
p_new = new.predict_proba(test[RAW_FEATURES])[:, 1]        # новая принимает сырые записи
res = {"n_test": len(test), "max_abs_diff": float(np.abs(p_hw1 - p_new).max()),
       "identical": bool(np.allclose(p_hw1, p_new))}
print(json.dumps(res, indent=2))
(ROOT / "reports" / "hw1_verification.json").write_text(json.dumps(res, indent=2))
