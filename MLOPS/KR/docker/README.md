# Задание 47. Модель из задания 46 в Docker-контейнере

REST-сервис на FastAPI, который отдаёт предсказания модели одобрения кредита из задания 46.

## Файлы
- `Dockerfile`: образ на `python:3.13-slim`, запуск не от root, HEALTHCHECK
- `main.py`: API (`GET /health`, `GET /model-info`, `POST /predict`, `POST /predict/batch`)
- `features.py`: генерация признаков, нужна для загрузки пайплайна
- `model/model.joblib`, `model/metrics.json`: модель и её метаданные
- `requirements.txt`: те же версии библиотек, что при обучении
- `example_request.json`: пример заявки

## Сборка и запуск
```bash
docker build -t loan-model:1.0 .
docker run -d --name loan-api -p 8000:8000 loan-model:1.0
docker ps
```

## Проверка
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @example_request.json
```
Ответ: `{"loan_status":"Approved","approval_probability":0.9983}`

Windows PowerShell:
```powershell
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" -InFile example_request.json
```

Документация API: http://localhost:8000/docs

## Остановка
```bash
docker stop loan-api
docker rm loan-api
```
