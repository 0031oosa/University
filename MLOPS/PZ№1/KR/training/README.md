# Задание 46. Обучение модели на датасете Kaggle (Loan Approval)

Датасет: [Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset), файл `data/loan_approval_dataset.csv` (4269 заявок).
Задача: предсказать, одобрят ли заявку на кредит.
Модель: GradientBoostingClassifier в sklearn-пайплайне (признаки, заполнение пропусков, масштабирование и кодирование, модель).

Результаты: F1 на 5-fold CV 0.9998. На отложенной выборке (854 заявки) F1 0.9991, accuracy 0.9988, ROC-AUC 1.0.

Почти идеальное качество связано с тем, что одобрение почти полностью определяется рейтингом CIBIL. Без этого признака ROC-AUC падает до 0.58 (см. ноутбук).

## Файлы
- `loan_approval_train.ipynb`: EDA, признаки, разбиение, сравнение моделей на 5-fold CV, подбор гиперпараметров, оценка, сохранение, выводы
- `features.py`: генерация признаков, используется и при обучении, и в сервисе
- `train_mlflow.py`, `MLproject`: эксперименты с логированием в MLflow
- `models/model.joblib`: обученный пайплайн
- `models/metrics.json`: параметры, метрики, md5 данных, версии библиотек
- `requirements.txt`: зависимости (Python 3.13)

## Запуск
```bash
pip install -r requirements.txt
jupyter notebook loan_approval_train.ipynb

mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
python train_mlflow.py --n-estimators 300 --learning-rate 0.05 --max-depth 2
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 mlflow run . --env-manager local --experiment-name loan-approval -P n_estimators=300
```
