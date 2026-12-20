from pathlib import Path

# Входная матрица с листа: строки — товары, столбцы — пользователи, 0 — нет оценки
Path("sim.csv").write_text(
    "user,U1,U2,U3\n"
    "U1,0,0.9,0.7\n"
    "U2,0.9,0,0.6\n"
    "U3,0.7,0.6,0\n",
    encoding="utf-8",
)