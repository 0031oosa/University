# Пункт 5: образ сервиса модели оттока.
# Сборка из корня проекта:  docker build -f docker/Dockerfile -t churn-service:1 .
# Перед сборкой модель должна быть в models/ (dvc pull / dvc repro).
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CHURN_ROOT=/app \
    LOG_DIR=/app/logs \
    MODEL_SOURCE=file

WORKDIR /app

# зависимости отдельным слоем: пересобираются только при изменении requirements
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# код модели (пакет churn) и сервиса
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir --no-deps . && rm -rf build src/*.egg-info
COPY service ./service
COPY params.yaml .

# артефакты модели, полученные пайплайном DVC
COPY models/model.joblib models/model_meta.json models/reference_profile.json ./models/

RUN useradd --create-home --system app && mkdir -p /app/logs && chown -R app:app /app/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

# один процесс uvicorn: счётчики Prometheus живут в памяти процесса;
# масштабирование делается репликами контейнера за балансировщиком
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
