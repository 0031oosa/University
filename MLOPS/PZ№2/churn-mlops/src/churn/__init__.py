"""Модель оттока клиентов Telco: общий код для пайплайна DVC, MLflow и сервиса."""
import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
