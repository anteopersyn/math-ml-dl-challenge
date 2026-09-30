import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from feats import load, base_features, te_features

X, y, _ = load()
F, L = base_features(X)
KEYS = ["company", "language"]

# folds précalculés (3 répétitions x 5 folds), encodage cible refait dans chaque fold
FOLDS = []
for rep in range(3):
    for tr, va in KFold(5, shuffle=True, random_state=rep).split(F):
        a, b = te_features({k: L[k].iloc[tr] for k in KEYS}, y[tr], {k: L[k].iloc[va] for k in KEYS}, KEYS, seed=rep)
        FOLDS.append((tr, va, pd.concat([F.iloc[tr], a], axis=1), pd.concat([F.iloc[va], b], axis=1)))


def score(p, n_rounds=3000):
    """MSE moyen + meilleur nombre d'arbres commun (courbe de validation moyennée sur les folds)."""
    curves = []
    for tr, va, Ftr, Fva in FOLDS:
        m = xgb.XGBRegressor(n_estimators=n_rounds, n_jobs=8, random_state=0, eval_metric="rmse", **p)
        m.fit(Ftr, y[tr], eval_set=[(Fva, y[va])], verbose=False)
        curves.append(np.array(m.evals_result()["validation_0"]["rmse"]) ** 2)
    c = np.mean(curves, axis=0)
    return c.min(), int(c.argmin()) + 1


import ast, os

# reprise : on relit les configurations déjà évaluées dans tune.log
results = []
if os.path.exists("tune.log"):
    for line in open("tune.log"):
        parts = line.split(" ", 3)
        if len(parts) == 4 and parts[0].isdigit():
            results.append((float(parts[1]), int(parts[2]), ast.literal_eval(parts[3])))
done = len(results)
log = open("tune.log", "a")

rng = np.random.default_rng(42)
for i in range(60):
    p = dict(learning_rate=0.01,
             max_depth=int(rng.integers(2, 8)),
             min_child_weight=float(rng.choice([1, 3, 5, 10, 20, 40])),
             subsample=float(rng.uniform(0.5, 1.0)),
             colsample_bytree=float(rng.uniform(0.3, 1.0)),
             reg_lambda=float(10 ** rng.uniform(-1, 1.5)),
             reg_alpha=float(10 ** rng.uniform(-2, 1)),
             gamma=float(rng.choice([0, 0, 0.01, 0.05, 0.1])))
    if i < done:  # même tirage aléatoire, déjà évalué
        continue
    s, n = score(p)
    results.append((s, n, p))
    log.write(f"{i} {s:.4f} {n} {p}" + chr(10))
    log.flush()
    json.dump(sorted(results, key=lambda r: r[0])[:10], open("best_params.json", "w"), indent=1)

print("BEST", sorted(results, key=lambda r: r[0])[:3])
