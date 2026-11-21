# Одобрение кредита: обучение модели и упаковка в Docker

Контрольная работа по MLOps, задания 46 и 47.

Датасет: [Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset) с Kaggle, 4269 заявок на кредит. Задача: предсказать, одобрят ли заявку.
Модель: GradientBoostingClassifier в sklearn-пайплайне. На отложенной выборке F1 0.9991, accuracy 0.9988.

## Структура
- `training/`: задание 46. Ноутбук с обучением, модель `models/model.joblib`, скрипт экспериментов с MLflow
- `docker/`: задание 47. REST-сервис на FastAPI с этой моделью и Dockerfile

## Обучение
```bash
cd training
pip install -r requirements.txt
jupyter notebook loan_approval_train.ipynb
```

## Запуск в контейнере
```bash
cd docker
docker build -t loan-model:1.0 .
docker run -d -p 8000:8000 loan-model:1.0
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @example_request.json
```
Документация API: http://localhost:8000/docs
