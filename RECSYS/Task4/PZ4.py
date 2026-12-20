from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RATINGS_FILE = BASE_DIR / "ratings.csv"
SIM_FILE = BASE_DIR / "sim.csv"
EXCLUDE = ["U4"]
K = 1
TOP_N = 1


def to_user_item(ratings):
    R = ratings.T.astype(float)
    R = R.mask(R == 0)
    R.index.name, R.columns.name = "user", "item"
    return R


def user_means(R):
    return R.mean(axis=1)


def popular_items(R):
    pop = pd.DataFrame({"mean": R.mean(axis=0), "count": R.notna().sum(axis=0)})
    return pop.sort_values(["mean", "count"], ascending=False, kind="mergesort")


def neighbors(a, item, R, S, k=1):
    raters = R.index[R[item].notna()].drop(a, errors="ignore")
    sims = S.loc[a, raters]
    sims = sims[sims != 0].sort_values(ascending=False, kind="mergesort")
    return sims if k <= 0 else sims.head(k)


def predict(a, item, R, S, means, k=1):
    nb = neighbors(a, item, R, S, k)
    if nb.empty:
        return float(means[a])
    dev = R.loc[nb.index, item] - means[nb.index]
    return float(means[a] + (dev * nb).sum() / nb.abs().sum())


def explain(a, item, R, S, means, k=1):
    nb = neighbors(a, item, R, S, k)
    pr = predict(a, item, R, S, means, k)
    num = " + ".join(f"({R.at[u, item]:g} - {means[u]:.2f})*{s:.2f}" for u, s in nb.items())
    den = " + ".join(f"{abs(s):.2f}" for s in nb)
    return f"Pr({a},{item}) = {means[a]:.2f} + [{num}] / ({den}) = {pr:.3f}   K = {list(nb.index)}"


def predict_all(R, S, k=1):
    means = user_means(R)
    P = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
    for a in R.index:
        if R.loc[a].isna().all():
            continue
        for item in R.columns[R.loc[a].isna()]:
            P.at[a, item] = predict(a, item, R, S, means, k)
    return P


def recommend(R, S, popularity, k=1, top_n=1):
    P = predict_all(R, S, k)
    rows = []
    for a in R.index:
        if R.loc[a].isna().all():
            top = popularity["mean"].head(top_n)
            rows += [(a, item, score, "cold_start") for item, score in top.items()]
        elif R.loc[a].notna().all():
            rows.append((a, None, np.nan, "all_rated"))
        else:
            best = P.loc[a].dropna().sort_values(ascending=False, kind="mergesort").head(top_n)
            rows += [(a, item, score, "user_based") for item, score in best.items()]
    return pd.DataFrame(rows, columns=["user", "item", "score", "method"])


def main():
    R_all = to_user_item(pd.read_csv(RATINGS_FILE, index_col=0))
    S = pd.read_csv(SIM_FILE, index_col=0)

    R = R_all.drop(index=EXCLUDE)
    R.loc["new_user"] = np.nan

    means = user_means(R)
    popularity = popular_items(R_all)
    recs = recommend(R, S, popularity, K, TOP_N)

    print("Оценки:")
    print(R.to_string(na_rep="-", float_format=lambda x: f"{x:g}"), end="\n\n")
    print("Расчёт по формуле:")
    for r in recs[recs["method"] == "user_based"].itertuples():
        print(" ", explain(r.user, r.item, R, S, means, K))
    print("\nПопулярность товаров:")
    print(popularity.round(3).to_string(), end="\n\n")
    print("Рекомендации:")
    print(recs.round(3).to_string(index=False, na_rep="-"))


if __name__ == "__main__":
    main()