"""Entraîne la meilleure config courante sur tout le train et écrit les prédictions test (format du site)."""
import json
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from feats import load, base_features, te_features

X, y, T = load()
F, L = base_features(X)
Ft, Lt = base_features(T)
KEYS = ["company", "language"]

RANK = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = sys.argv[2] if len(sys.argv) > 2 else "pred_best_current.txt"
s, n, p = json.load(open("best_params.json"))[RANK]
print(f"config CV={s:.4f}, n_estimators={n}", p, file=sys.stderr)

preds = []
for seed in range(5):  # moyenne sur 5 graines (encodage OOF + sous-échantillonnage xgboost)
    a, b = te_features({k: L[k] for k in KEYS}, y, {k: Lt[k] for k in KEYS}, KEYS, seed=seed)
    m = xgb.XGBRegressor(n_estimators=n, n_jobs=2, random_state=seed, **p)
    m.fit(pd.concat([F, a], axis=1), y)
    preds.append(m.predict(pd.concat([Ft, b], axis=1)))

logp = np.clip(np.mean(preds, axis=0), 0, None)
rev = np.round(10 ** logp.astype(np.float64) - 1, -1).astype(np.int64)
out = ", ".join(str(v) for v in rev)
open(OUT, "w").write(out)
print(len(rev), file=sys.stderr)
