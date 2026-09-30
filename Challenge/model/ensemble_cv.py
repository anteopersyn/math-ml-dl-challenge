"""CV de la moyenne des 5 meilleures configs vs la meilleure seule (mêmes folds que tune.py)."""
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from feats import load, base_features, te_features

X, y, _ = load()
F, L = base_features(X)
KEYS = ["company", "language"]
top = json.load(open("best_params.json"))[:5]
single, ens = [], []
for rep in range(3):
    o1, o5 = np.zeros(len(y)), np.zeros(len(y))
    for tr, va in KFold(5, shuffle=True, random_state=rep).split(F):
        a, b = te_features({k: L[k].iloc[tr] for k in KEYS}, y[tr], {k: L[k].iloc[va] for k in KEYS}, KEYS, seed=rep)
        Ftr, Fva = pd.concat([F.iloc[tr], a], axis=1), pd.concat([F.iloc[va], b], axis=1)
        ps = [xgb.XGBRegressor(n_estimators=n, n_jobs=4, random_state=rep, **p).fit(Ftr, y[tr]).predict(Fva) for _, n, p in top]
        o1[va], o5[va] = ps[0], np.mean(ps, axis=0)
    single.append(np.mean((o1.clip(0) - y) ** 2)); ens.append(np.mean((o5.clip(0) - y) ** 2))
print("single", np.mean(single), "ensemble5", np.mean(ens), flush=True)
