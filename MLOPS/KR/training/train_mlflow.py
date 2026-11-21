import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.data
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_COLUMNS, add_features

RANDOM_STATE = 42


def build_pipeline(params: dict) -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", preprocess),
        ("model", GradientBoostingClassifier(**params)),
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--data", default="data/loan_approval_dataset.csv")
    parser.add_argument("--experiment", default="loan-approval")
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(args.experiment)

    df = pd.read_csv(args.data, skipinitialspace=True)
    X = df[RAW_COLUMNS]
    y = (df["loan_status"] == "Approved").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    params = {
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "max_depth": args.max_depth,
        "random_state": RANDOM_STATE,
    }
    pipeline = build_pipeline(params)
    run_name = f"gb_n{args.n_estimators}_lr{args.learning_rate}_d{args.max_depth}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"model_type": "GradientBoostingClassifier", "dataset": "kaggle-loan-approval"})
        mlflow.log_params(params)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_input(
            mlflow.data.from_pandas(df, source=args.data, targets="loan_status", name="loan-approval"),
            context="training",
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1")
        for fold, score in enumerate(cv_f1):
            mlflow.log_metric("cv_f1_fold", score, step=fold)
        mlflow.log_metrics({"cv_f1_mean": cv_f1.mean(), "cv_f1_std": cv_f1.std()})

        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        test_metrics = {
            "test_f1": f1_score(y_test, pred),
            "test_accuracy": accuracy_score(y_test, pred),
            "test_roc_auc": roc_auc_score(y_test, proba),
        }
        mlflow.log_metrics(test_metrics)

        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, cmap="Blues",
                                                display_labels=["Rejected", "Approved"])
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        signature = infer_signature(X_train, pipeline.predict_proba(X_train)[:, 1])
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="cloudpickle",
            signature=signature,
            input_example=X_train.head(3),
            code_paths=["features.py"],
            registered_model_name="loan-approval" if args.register else None,
        )

        print(f"run_id={run.info.run_id}")
        print({k: round(v, 4) for k, v in test_metrics.items()}, "| cv_f1", round(cv_f1.mean(), 4))


if __name__ == "__main__":
    main()
