"""DVC-стадия prepare: очистка, удаление дубликатов, разбиение train/test (как в ДЗ1)
+ добавление размеченных данных обратной связи из продакшена.

Выход: data/processed/train.csv, test.csv (в «сыром» формате — очистка выполняется
внутри пайплайна модели), reports/data_stats.json.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ROOT, load_params, md5, write_json
from .features import ID_COL, RAW_FEATURES, TARGET, clean_features

OUT = ROOT / "data" / "processed"


def main():
    p = load_params()
    raw_path = ROOT / p["data"]["raw_path"]
    raw = pd.read_csv(raw_path)

    # дубликаты определяем после очистки (как в ДЗ1), сохраняем исходные строки
    cleaned = clean_features(raw).assign(**{TARGET: raw[TARGET]})
    keep = ~cleaned.duplicated()
    data = raw.loc[keep].reset_index(drop=True)
    y = data[TARGET].map({"No": 0, "Yes": 1})

    train, test = train_test_split(data, test_size=p["data"]["test_size"], stratify=y,
                                   random_state=p["data"]["random_state"])

    # обратная связь: новые размеченные клиенты попадают в обучение,
    # и (если они были в тестовой выборке) исключаются из теста, чтобы не было утечки
    fb_path = ROOT / p["data"]["feedback_path"]
    feedback = pd.read_csv(fb_path) if fb_path.exists() and fb_path.stat().st_size > 0 else pd.DataFrame()
    n_fb = len(feedback)
    if n_fb:
        feedback = feedback.drop_duplicates(subset=ID_COL, keep="last")
        test = test[~test[ID_COL].isin(feedback[ID_COL])]
        train = train[~train[ID_COL].isin(feedback[ID_COL])]
        train = pd.concat([train, feedback[[ID_COL, *RAW_FEATURES, TARGET]]], ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)

    stats = {
        "raw_rows": len(raw), "raw_md5": md5(raw_path), "duplicates_removed": int((~keep).sum()),
        "feedback_rows": n_fb, "train_rows": len(train), "test_rows": len(test),
        "train_churn_rate": round(float(train[TARGET].eq("Yes").mean()), 4),
        "test_churn_rate": round(float(test[TARGET].eq("Yes").mean()), 4),
    }
    write_json(stats, ROOT / "reports" / "data_stats.json")
    print(stats)


if __name__ == "__main__":
    main()
