"""Статический дашборд мониторинга по журналам сервиса (без Prometheus/Grafana).

Источники: logs/requests.jsonl, logs/predictions.jsonl, logs/feedback.jsonl,
reports/monitoring/drift_phase*.json. Результат: reports/monitoring/dashboard.png.
python monitoring/dashboard.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOGS, OUT = ROOT / "logs", ROOT / "reports" / "monitoring"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
WARN, CRIT, GRID, INK2 = "#fbb315", "#ec4647", "#e6e6e6", "#666666"
BIN = "10s"

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.titleweight": "bold", "axes.titlesize": 10.5,
                     "font.size": 9, "axes.edgecolor": "#999999"})


def read(name):
    p = LOGS / name
    return pd.read_json(p, lines=True) if p.exists() and p.stat().st_size else pd.DataFrame()


def main():
    req, pred, fb = read("requests.jsonl"), read("predictions.jsonl"), read("feedback.jsonl")
    req["ts"] = pd.to_datetime(req["ts"])
    pred["ts"] = pd.to_datetime(pred["ts"])
    t0 = req["ts"].min()
    req["t"] = (req["ts"] - t0).dt.total_seconds()
    pred["t"] = (pred["ts"] - t0).dt.total_seconds()
    boundary = (pd.to_datetime(fb["ts"]).min() - t0).total_seconds() if len(fb) else None
    p1 = json.loads((OUT / "drift_phase1_normal.json").read_text(encoding="utf-8"))
    p2 = json.loads((OUT / "drift_phase2_drift.json").read_text(encoding="utf-8"))
    pr = req[req["path"] == "/predict"].copy()
    pr["bin"] = (pr["t"] // 10 * 10).astype(int)

    fig, axes = plt.subplots(3, 2, figsize=(13, 11.5))
    fig.suptitle("Мониторинг сервиса churn-service: SLO, прогнозы и дрейф данных (симуляция)",
                 fontsize=13, fontweight="bold", y=0.995)

    def phase_line(ax):
        if boundary is not None:
            ax.axvline(boundary, color=INK2, ls="--", lw=1)
            ax.text(boundary, ax.get_ylim()[1], "  начало дрейфа", color=INK2, va="top", fontsize=8)

    # 1. запросы по статусам
    ax = axes[0, 0]
    counts = pr.pivot_table(index="bin", columns="status", values="t", aggfunc="count", fill_value=0)
    ok = counts.get(200, pd.Series(0, index=counts.index))
    bad = counts.drop(columns=[200], errors="ignore").sum(axis=1)
    ax.bar(counts.index, ok / 10, width=8, color=BLUE, label="200 OK")
    ax.bar(counts.index, bad / 10, width=8, bottom=ok / 10, color=WARN, label="4xx (невалидный запрос)")
    ax.set(title="Запросы /predict в секунду", xlabel="время, с", ylabel="запросов/с",
           ylim=(0, (ok + bad).max() / 10 * 1.45))
    ax.legend(loc="upper left", frameon=False, ncol=2)
    phase_line(ax)

    # 2. задержка
    ax = axes[0, 1]
    lat = pr[pr["status"] == 200].groupby("bin")["latency_ms"]
    ax.plot(lat.median().index, lat.median().values, color=BLUE, lw=2, label="p50")
    ax.plot(lat.quantile(0.95).index, lat.quantile(0.95).values, color=ORANGE, lw=2, label="p95")
    ax.axhline(300, color=CRIT, lw=1, ls=":")
    ax.text(ax.get_xlim()[0], 300, " SLO p95 = 300 мс", color=CRIT, va="bottom", fontsize=8)
    p95_all = pr.loc[pr["status"] == 200, "latency_ms"].quantile(0.95)
    ax.set(title=f"Задержка /predict, мс (p95 за весь период: {p95_all:.0f} мс)", xlabel="время, с",
           ylabel="мс", ylim=(0, 330))
    ax.legend(loc="center right", frameon=False)
    phase_line(ax)

    # 3. доля ошибок
    ax = axes[1, 0]
    req["bin30"] = (req["t"] // 30 * 30).astype(int)
    g = req[req["path"] != "/metrics"].groupby("bin30")["status"]
    e4 = g.apply(lambda s: s.between(400, 499).mean()) * 100
    e5 = g.apply(lambda s: (s >= 500).mean()) * 100
    ax.plot(e4.index, e4.values, color=WARN, lw=2, marker="o", ms=4, label="4xx")
    ax.plot(e5.index, e5.values, color=CRIT, lw=2, marker="o", ms=4, label="5xx")
    ax.axhline(1, color=CRIT, lw=1, ls=":")
    ax.axhline(5, color=WARN, lw=1, ls=":")
    ax.text(ax.get_xlim()[1], 1, "алерт 5xx > 1% ", color=CRIT, va="bottom", ha="right", fontsize=8)
    ax.text(ax.get_xlim()[1], 5, "алерт 4xx > 5% ", color=WARN, va="bottom", ha="right", fontsize=8)
    tot4 = (req["status"].between(400, 499)).mean() * 100
    tot5 = (req["status"] >= 500).mean() * 100
    ax.set(title=f"Доля ошибок, % (всего: 4xx {tot4:.1f}%, 5xx {tot5:.1f}%)", xlabel="время, с", ylabel="%",
           ylim=(-0.3, 7))
    ax.legend(loc="upper left", frameon=False, ncol=2)
    phase_line(ax)

    # 4. доля прогнозов «уйдёт»
    ax = axes[1, 1]
    pred["bin"] = (pred["t"] // 10 * 10).astype(int)
    rate = pred.groupby("bin")["churn"].mean() * 100
    ax.plot(rate.index, rate.values, color=ORANGE, lw=2, marker="o", ms=4, label="в окне 10 с")
    ref = p1["reference_pred_positive_rate"] * 100
    ax.axhline(ref, color=BLUE, lw=1.5, ls="--")
    ax.axhspan(ref - 10, ref + 10, color=BLUE, alpha=0.08)
    ax.text(ax.get_xlim()[0], ref + 10, " эталон ±10 п.п.", color=BLUE, va="bottom", fontsize=8)
    ax.set(title=f"Доля прогнозов «уйдёт», % (фаза 1: {p1['pred_positive_rate']:.0%}, "
                 f"фаза 2: {p2['pred_positive_rate']:.0%})", xlabel="время, с", ylabel="%", ylim=(0, 100))
    phase_line(ax)

    # 5. PSI по признакам
    ax = axes[2, 0]
    feats = sorted(p2["psi"], key=lambda f: p2["psi"][f], reverse=True)[:10][::-1]
    y = np.arange(len(feats))
    ax.barh(y + 0.2, [p1["psi"][f] for f in feats], height=0.38, color=BLUE, label="фаза 1 (норма)")
    ax.barh(y - 0.2, [p2["psi"][f] for f in feats], height=0.38, color=ORANGE, label="фаза 2 (дрейф)")
    ax.axvline(0.1, color=WARN, lw=1, ls=":")
    ax.axvline(0.2, color=CRIT, lw=1, ls=":")
    ax.text(0.2, len(feats) - 0.4, " порог алерта 0.2", color=CRIT, fontsize=8)
    ax.set_yticks(y, feats)
    ax.set(title="PSI признаков относительно обучающей выборки (топ-10)", xlabel="PSI")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False)

    # 6. распределение вероятности
    ax = axes[2, 1]
    if boundary is not None:
        a, b = pred.loc[pred["t"] < boundary, "churn_probability"], pred.loc[pred["t"] >= boundary, "churn_probability"]
        bins = np.linspace(0, 1, 21)
        ax.hist(a, bins=bins, color=BLUE, alpha=0.55, density=True, label=f"фаза 1, среднее {a.mean():.2f}")
        ax.hist(b, bins=bins, color=ORANGE, alpha=0.55, density=True, label=f"фаза 2, среднее {b.mean():.2f}")
        ax.axvline(p1.get("threshold", pred["threshold"].iloc[0]) if "threshold" in p1 else pred["threshold"].iloc[0],
                   color=INK2, ls="--", lw=1)
    ax.set(title="Распределение вероятности оттока (пунктир: порог)", xlabel="вероятность", ylabel="плотность")
    ax.legend(loc="upper center", frameon=False)

    status = (f"Фаза 1: {p1['status'].upper()}  |  Фаза 2: {p2['status'].upper()}. "
              + "; ".join(p2["reasons"]))
    fig.text(0.5, 0.005, status, ha="center", fontsize=8.5, color=CRIT if p2["status"] == "retrain" else INK2,
             wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "dashboard.png", dpi=120)
    print("saved", OUT / "dashboard.png")


if __name__ == "__main__":
    main()
