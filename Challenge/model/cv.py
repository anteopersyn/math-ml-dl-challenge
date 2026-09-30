import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from feats import load, base_features, te_features

X, y, _ = load()
F, L = base_features(X)

PARAMS = dict(n_estimators=600, learning_rate=0.02, max_depth=4, min_child_weight=5, subsample=0.8,
              colsample_bytree=0.7, reg_lambda=1.0, reg_alpha=0.0, n_jobs=8)


def cv(te_keys, params=PARAMS, drop=(), reps=(0, 1, 2)):
    scores = []
    for rep in reps:
        oof = np.zeros(len(y))
        for tr, va in KFold(5, shuffle=True, random_state=rep).split(F):
            Ftr, Fva = F.iloc[tr].drop(columns=list(drop)), F.iloc[va].drop(columns=list(drop))
            if te_keys:
                Ltr = {k: L[k].iloc[tr] for k in te_keys}
                Lva = {k: L[k].iloc[va] for k in te_keys}
                a, b = te_features(Ltr, y[tr], Lva, te_keys, seed=rep)
                Ftr, Fva = pd.concat([Ftr, a], axis=1), pd.concat([Fva, b], axis=1)
            m = xgb.XGBRegressor(**params, random_state=rep).fit(Ftr, y[tr])
            oof[va] = m.predict(Fva).clip(0, None)
        scores.append(np.mean((oof - y) ** 2))
    return np.mean(scores), np.std(scores)


if __name__ == "__main__":
    print("base", cv([]))
    print("company", cv(["company"]))
    for keys in [["company","collection"], ["company","language"], ["company","writer"], ["company","dop"], ["company","composer"], ["company","producer"]]:
        print(keys, cv(keys))
