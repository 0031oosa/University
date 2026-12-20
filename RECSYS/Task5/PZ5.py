from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RATINGS_FILE = BASE_DIR / "ratings.csv"
SIM_FILE = None  # BASE_DIR / "sim_sheet.csv"
TARGET = "P3"
THRESHOLD = 0.85
TOP_K = 0
REC_THRESHOLD = 0
NEW_USER = "new_user"


def cosine_matrix(R):
    X = R.to_numpy(dtype=float)
    norm = np.linalg.norm(X, axis=1)
    norm[norm == 0] = 1
    S = X @ X.T / np.outer(norm, norm)
    np.fill_diagonal(S, 0)
    return pd.DataFrame(S, index=R.index, columns=R.index)


def close_items(S, target, threshold=THRESHOLD, top_k=TOP_K):
    sims = S[target].drop(target).sort_values(ascending=False, kind="mergesort")
    return sims.head(top_k) if top_k > 0 else sims[sims >= threshold]


def user_means(R):
    return R[R > 0].mean(axis=0)


def item_means(R):
    pop = pd.DataFrame({"mean": R[R > 0].mean(axis=1), "count": (R > 0).sum(axis=1)})
    return pop.sort_values(["mean", "count"], ascending=False, kind="mergesort")


def predict(user, item, C, S):
    K = [j for j in C.index if j != item and C.loc[j, user] > 0]
    w = S.loc[item, K]
    if w.abs().sum() == 0:
        return np.nan, K
    return float((C.loc[K, user] * w).sum() / w.abs().sum()), K


def formula(user, item, C, S, K, pr):
    num = " + ".join(f"{C.loc[j, user]:g}*{S.loc[item, j]:.3f}" for j in K)
    den = " + ".join(f"{abs(S.loc[item, j]):.3f}" for j in K)
    return f"Pr({user},{item}) = ({num}) / ({den}) = {pr:.3f}   K = {K}"


def run(ratings, S, sim_title="косинус"):
    users = ratings.columns[(ratings > 0).any()]
    new_users = ratings.columns[(ratings == 0).all()]

    print("Матрица предпочтений:")
    print(ratings, "\n")
    print(f"Матрица сходства товаров ({sim_title}):")
    print(S.round(3), "\n")

    close = close_items(S, TARGET, THRESHOLD, TOP_K)
    sims = S[TARGET].drop(TARGET).sort_values(ascending=False, kind="mergesort")
    rule = f"{TOP_K} самых похожих" if TOP_K > 0 else f"cos >= {THRESHOLD}"
    print(f"Сходство с {TARGET} ({rule}):")
    print(pd.DataFrame({"cos": sims.round(3), "близкий": np.where(sims.index.isin(close.index), "да", "нет")}), "\n")

    C = ratings.loc[[TARGET, *close.index], users]
    print("Матрица близких товаров:")
    print(C, "\n")

    means = user_means(ratings)
    border_name = "порог" if REC_THRESHOLD > 0 else "средняя"
    rows = []
    print("Прогнозные оценки:")
    for user in users:
        for item in C.index[C[user] == 0]:
            pr, K = predict(user, item, C, S)
            border = REC_THRESHOLD if REC_THRESHOLD > 0 else means[user]
            print("  " + (formula(user, item, C, S, K, pr) if K else f"Pr({user},{item}): нет оценённых близких товаров"))
            decision = "рекомендовать" if pr >= border else "не рекомендовать"
            rows.append({"user": user, "item": item, "Pr": round(pr, 3), border_name: round(border, 3), "решение": decision})
    if not rows:
        print("  в матрице близких товаров нет нулей")
    print()

    pop = item_means(ratings)
    print("Средний рейтинг товаров:")
    print(pop.round(3), "\n")
    for user in new_users:
        rows.append({"user": user, "item": pop.index[0], "Pr": round(pop["mean"].iloc[0], 3), border_name: "-",
                     "решение": "рекомендовать (новый пользователь)"})

    print("Рекомендации:")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ratings = pd.read_csv(RATINGS_FILE, index_col=0)
    if NEW_USER not in ratings.columns:
        ratings[NEW_USER] = 0
    if SIM_FILE:
        run(ratings, pd.read_csv(SIM_FILE, index_col=0), "с листа")
    else:
        run(ratings, cosine_matrix(ratings))


if __name__ == "__main__":
    main()