"""Общие функции MLflow: подключение к трекинг-серверу и реестру моделей."""
import os

import mlflow
from mlflow import MlflowClient

from .config import ROOT

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def setup(params: dict, experiment: str | None = None) -> MlflowClient:
    uri = os.environ.get("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = f"sqlite:///{ROOT / uri.removeprefix('sqlite:///')}"   # путь относительно корня проекта
    mlflow.set_tracking_uri(uri)
    name = experiment or params["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / "mlartifacts" / name).as_uri())
    mlflow.set_experiment(name)
    return MlflowClient()


def get_alias_version(client: MlflowClient, model_name: str, alias: str):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except Exception:
        return None
