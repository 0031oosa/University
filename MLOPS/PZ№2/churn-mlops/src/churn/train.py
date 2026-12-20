"""DVC-стадия train: обучение модели ДЗ1 с параметрами из params.yaml.

* 5-fold CV на train -> out-of-fold прогнозы -> порог по максимуму F1 и CV-метрики;
* обучение на всём train, сохранение models/model.joblib + models/model_meta.json;
* эталонный профиль признаков для мониторинга дрейфа (models/reference_profile.json);
* логирование запуска в MLflow и регистрация версии в Model Registry (алиас challenger).
"""
import os
from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import metrics as M
from .config import ROOT, load_params, md5, write_json
from .drift import build_profile
from .features import RAW_FEATURES, TARGET, build_pipeline
from .tracking import get_alias_version, setup

MODELS = ROOT / "models"
# Типы внутри нашего пайплайна, которые MLflow (формат skops) должен считать доверенными:
# модель обучена нами же в этом пайплайне.
TRUSTED_TYPES = [
    "churn.features.augment", "churn.features.clean_features", "imblearn.base.FunctionSampler",
    "imblearn.pipeline.Pipeline", "imblearn.under_sampling._prototype_selection._random_under_sampler.RandomUnderSampler",
    "sklearn.tree._tree.Tree",
]


def flat(d: dict, prefix="") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def main():
    p = load_params()
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    X, y = train[RAW_FEATURES], train[TARGET].map({"No": 0, "Yes": 1})

    cv = StratifiedKFold(n_splits=p["train"]["cv_folds"], shuffle=True, random_state=p["data"]["random_state"])
    oof = cross_val_predict(build_pipeline(p), X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    threshold, _ = M.best_threshold(y, oof)
    cv_metrics = {k: round(v, 4) for k, v in M.compute(y, oof, threshold).items()}

    model = build_pipeline(p).fit(X, y)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "model.joblib")

    train_proba = model.predict_proba(X)[:, 1]
    write_json(build_profile(X, oof, threshold), MODELS / "reference_profile.json")

    meta = {
        "model_type": p["model"]["type"], "params": p["model"], "resampling": p["resampling"],
        "threshold": round(threshold, 4), "cv_metrics": cv_metrics,
        "train_rows": len(train), "train_md5": md5(ROOT / "data/processed/train.csv"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": RAW_FEATURES,
    }

    if os.environ.get("CHURN_NO_MLFLOW") != "1":
        client = setup(p)
        name = p["mlflow"]["registered_model"]
        with mlflow.start_run(run_name=f"dvc-train-{p['model']['type']}") as run:
            mlflow.set_tags({"stage": "dvc-train", "data_md5": meta["train_md5"],
                             "raw_md5": md5(ROOT / p["data"]["raw_path"])})
            mlflow.log_params(flat({k: p[k] for k in ("model", "resampling", "features")}))
            mlflow.log_param("threshold", meta["threshold"])
            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items()})
            mlflow.log_artifact(str(ROOT / "params.yaml"))
            mlflow.log_artifact(str(MODELS / "reference_profile.json"))
            info = mlflow.sklearn.log_model(
                model, name="model", registered_model_name=name,
                code_paths=[str(ROOT / "src" / "churn")],
                signature=infer_signature(X.head(50), train_proba[:50]),
                input_example=X.head(3),
                skops_trusted_types=TRUSTED_TYPES,
            )
            version = info.registered_model_version
            client.set_model_version_tag(name, version, "threshold", str(meta["threshold"]))
            client.set_registered_model_alias(name, "challenger", version)
            if get_alias_version(client, name, "champion") is None:   # самая первая модель
                client.set_registered_model_alias(name, "champion", version)
            meta.update(mlflow_run_id=run.info.run_id, model_version=str(version))

    write_json(meta, MODELS / "model_meta.json")
    write_json(cv_metrics, ROOT / "reports" / "cv_metrics.json")
    print(f"threshold={threshold:.4f}", cv_metrics)


if __name__ == "__main__":
    main()
