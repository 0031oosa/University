# Основные команды проекта (Linux/macOS; в Windows — те же команды вручную)
.PHONY: install data repro experiments test serve docker-build up simulate dashboard drift retrain mlflow-ui

install:        ## зависимости + пакет churn в режиме разработки
	pip install -r requirements.txt && pip install -e .

data:           ## скачать данные и артефакты из DVC-хранилища
	dvc pull

repro:          ## пайплайн prepare -> train -> evaluate (пункты 1-3)
	dvc repro && dvc metrics show

experiments:    ## серия экспериментов в MLflow (пункт 4)
	python -m churn.experiments

test:
	python -m pytest -q

serve:          ## сервис локально (пункт 6)
	uvicorn service.app:app --host 0.0.0.0 --port 8000

docker-build:   ## образ сервиса (пункт 5)
	docker build -f docker/Dockerfile -t churn-service:latest .

up:             ## сервис + MLflow + Prometheus + Grafana (пункты 5-7)
	docker compose -f docker/docker-compose.yml up -d --build

simulate:       ## имитация трафика с дрейфом и обратной связью (пункт 7)
	python scripts/simulate_traffic.py --url http://localhost:8000

dashboard:      ## статический дашборд по логам
	python monitoring/dashboard.py

drift:          ## разовая проверка дрейфа; код выхода 2 = нужно переобучение
	python -m service.drift_job --url http://localhost:8000 --out reports/monitoring

retrain:        ## переобучение по обратной связи (пункт 8)
	python -m churn.retrain --drift-report $$(ls -t reports/monitoring/drift_*.json | head -1)

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
