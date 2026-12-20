"""Перенос локального MLflow (mlflow.db + mlartifacts/) в другую папку.

MLflow хранит абсолютные пути к артефактам. Если проект скопирован/распакован в другое место,
запустите один раз:  python scripts/relocate_mlflow.py
Скрипт заменит старый корень проекта на текущий во всех путях в mlflow.db.
"""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
db = sqlite3.connect(ROOT / "mlflow.db")
cur = db.cursor()
loc = cur.execute("select artifact_location from experiments where artifact_location like 'file://%mlartifacts%'").fetchone()
if not loc:
    raise SystemExit("в mlflow.db нет локальных артефактов")
old = loc[0].removeprefix("file://").split("/mlartifacts")[0]
new = ROOT.as_posix()
if old == new:
    raise SystemExit("пути уже актуальны")
n = 0
for (table,) in cur.execute("select name from sqlite_master where type='table'").fetchall():
    for col in [r[1] for r in cur.execute(f"pragma table_info({table})") if "CHAR" in r[2].upper() or r[2].upper() == "TEXT"]:
        n += cur.execute(f"update {table} set {col} = replace({col}, ?, ?) where {col} like ?",
                         (old, new, f"%{old}%")).rowcount
db.commit()
print(f"{old} -> {new}: обновлено {n} значений")
