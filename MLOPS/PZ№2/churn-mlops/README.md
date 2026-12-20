# ДЗ №2 MLOps — модель оттока клиентов

Модель из ДЗ №1 (Telco Customer Churn, RandomForest):
DVC → MLflow → Docker → FastAPI-сервис → мониторинг → переобучение.

## Что сделано

1. **Модель из ДЗ1.** Код из ноутбука перенесён в пакет `src/churn`. Предобработка встроена в пайплайн,
   поэтому модель принимает сырые данные клиента. Прогнозы совпадают с моделью ДЗ1 (`scripts/verify_hw1.py`).
2. **Метрики.** На тесте: F1 = 0.62, ROC-AUC = 0.84, recall = 0.75, precision = 0.53. Посчитаны 95 % доверительные
   интервалы (`reports/metrics.json`).
3. **DVC.** Данные и обратная связь под DVC, пайплайн `prepare → train → evaluate` в `dvc.yaml`,
   параметры в `params.yaml`. Попробовал `dvc exp run` с другими параметрами.
4. **MLflow.** Серия экспериментов (RandomForest, LogReg, GradBoosting, разный ресэмплинг) и реестр моделей
   с алиасами `champion` / `challenger`. Разница между лучшими вариантами в пределах погрешности, поэтому
   оставил модель ДЗ1.
5. **Docker.** `docker/Dockerfile` для сервиса, `docker/docker-compose.yml` поднимает сервис, MLflow, Prometheus и Grafana.
6. **Сервис.** FastAPI: `/predict`, `/feedback`, `/monitoring/drift`, `/metrics`, `/admin/reload`. Есть тесты (`tests/`).
7. **Мониторинг.** Логи запросов и предсказаний, метрики Prometheus (задержка, ошибки, доля прогнозов),
   дашборд Grafana, алерты. Дрейф данных считается через PSI.
   Переобучение запускается, если:
   - PSI > 0.2 у 3 и более признаков или у ключевого признака;
   - доля прогнозов «уйдёт» сдвинулась больше чем на 10 п.п.;
   - F1 на обратной связи упал ниже 0.58;
   - модели больше 90 дней.
8. **Переобучение.** `src/churn/retrain.py` собирает обратную связь, делает новую версию данных в DVC
   и запускает `dvc repro`. Затем сравнивает новую модель со старой на одной выборке и, если новая
   не хуже, переводит на неё `champion`. Откат — `scripts/rollback.py`.
   Проверил на симуляции трафика с дрейфом: мониторинг поймал дрейф, новая модель (v5) заменила старую.

![Мониторинг](reports/monitoring/dashboard.png)

## Запуск

```bash
pip install -r requirements.txt
pip install -e .
dvc pull
dvc repro
python -m pytest -q
mlflow ui --backend-store-uri sqlite:///mlflow.db
docker compose -f docker/docker-compose.yml up -d --build
```

Сервис: http://localhost:8000/docs, Grafana: http://localhost:3000 (admin/admin).