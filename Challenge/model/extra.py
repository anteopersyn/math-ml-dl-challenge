"""Test de features supplémentaires avec les meilleurs hyperparamètres trouvés."""
import json
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from feats import load, base_features, te_features

X, y, _ = load()
F, L = base_features(X)
best = json.load(open("best_params.json"))[0]
N, P = best[1], best[2]
KEYS = ["company", "language"]

text = (X["keywords"].fillna("").str.replace(",", " ") + " " + X["summary"].fillna("") + " " + X["genre"].fillna("").str.replace(",", " "))


def run(variant, reps=(0, 1, 2)):
    sc = []
    for rep in reps:
        oof = np.zeros(len(y))
        for tr, va in KFold(5, shuffle=True, random_state=rep).split(F):
            keys = KEYS + (["director", "cast3"] if variant == "more_te" else [])
            a, b = te_features({k: L[k].iloc[tr] for k in keys}, y[tr], {k: L[k].iloc[va] for k in keys}, keys, seed=rep)
            Ftr, Fva = pd.concat([F.iloc[tr], a], axis=1), pd.concat([F.iloc[va], b], axis=1)
            if variant == "svd":
                v = TfidfVectorizer(min_df=3, stop_words="english", sublinear_tf=True).fit(text.iloc[tr])
                s = TruncatedSVD(10, random_state=0).fit(v.transform(text.iloc[tr]))
                cols = [f"svd{i}" for i in range(10)]
                Ftr[cols] = s.transform(v.transform(text.iloc[tr]))
                Fva[cols] = s.transform(v.transform(text.iloc[va]))
            if variant == "ridge_text":
                # prédiction ridge sur le texte, empilée out-of-fold
                v = TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=(1, 2))
                Ttr = v.fit_transform(text.iloc[tr])
                inner = np.zeros(len(tr))
                for a2, b2 in KFold(5, shuffle=True, random_state=rep).split(tr):
                    inner[b2] = Ridge(alpha=3).fit(Ttr[a2], y[tr][a2]).predict(Ttr[b2])
                Ftr["ridge_text"] = inner
                Fva["ridge_text"] = Ridge(alpha=3).fit(Ttr, y[tr]).predict(v.transform(text.iloc[va]))
            m = xgb.XGBRegressor(n_estimators=N, n_jobs=8, random_state=rep, **P).fit(Ftr, y[tr])
            oof[va] = m.predict(Fva).clip(0, None)
        sc.append(np.mean((oof - y) ** 2))
    return round(np.mean(sc), 4), round(np.std(sc), 4)


for v in sys.argv[1:]:
    print(v, run(v), flush=True)
