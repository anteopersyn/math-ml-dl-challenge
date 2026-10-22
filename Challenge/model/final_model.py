"""Modèle final : moyenne des 5 meilleures configs XGBoost + feature texte ridge empilée.
1) CV (5 folds x 3 répétitions, mêmes folds que tout le reste)  2) fit sur tout le train -> prédictions test."""
import json
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from feats import load, base_features, te_features

X, y, T = load()
F, L = base_features(X)
Ft, Lt = base_features(T)
KEYS = ["company", "language"]
TOP = json.load(open("best_params.json"))[:5]


def text_of(df):
    return (df["keywords"].fillna("").str.replace(",", " ") + " " + df["summary"].fillna("") + " "
            + df["genre"].fillna("").str.replace(",", " "))


TXT, TXTt = text_of(X), text_of(T)


def build(tr_F, tr_L, tr_txt, y_tr, ev_F, ev_L, ev_txt, seed):
    """Features d'entraînement (encodages out-of-fold) et d'évaluation (encodages ajustés sur tout tr)."""
    a, b = te_features({k: tr_L[k] for k in KEYS}, y_tr, {k: ev_L[k] for k in KEYS}, KEYS, seed=seed)
    Ftr, Fev = pd.concat([tr_F, a], axis=1), pd.concat([ev_F, b], axis=1)
    v = TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=(1, 2))
    Ttr = v.fit_transform(tr_txt)
    inner = np.zeros(len(y_tr))
    for a2, b2 in KFold(5, shuffle=True, random_state=seed).split(Ttr):
        inner[b2] = Ridge(alpha=3).fit(Ttr[a2], y_tr[a2]).predict(Ttr[b2])
    Ftr["ridge_text"] = inner
    Fev["ridge_text"] = Ridge(alpha=3).fit(Ttr, y_tr).predict(v.transform(ev_txt))
    return Ftr, Fev


def ensemble_predict(Ftr, y_tr, Fev, seed, n_jobs=8):
    ps = [xgb.XGBRegressor(n_estimators=n, n_jobs=n_jobs, random_state=seed, **p).fit(Ftr, y_tr).predict(Fev)
          for _, n, p in TOP]
    return np.mean(ps, axis=0)


if __name__ == "__main__":
    if "--skip-cv" not in sys.argv:
        scores = []
        for rep in range(3):
            oof = np.zeros(len(y))
            for tr, va in KFold(5, shuffle=True, random_state=rep).split(F):
                Ftr, Fva = build(F.iloc[tr], {k: L[k].iloc[tr] for k in KEYS}, TXT.iloc[tr], y[tr],
                                 F.iloc[va], {k: L[k].iloc[va] for k in KEYS}, TXT.iloc[va], rep)
                oof[va] = ensemble_predict(Ftr, y[tr], Fva, rep)
            scores.append(np.mean((oof.clip(0) - y) ** 2))
            print(f"rep {rep}: {scores[-1]:.4f}", flush=True)
        print(f"CV ensemble5 + ridge_text: {np.mean(scores):.4f} +/- {np.std(scores):.4f}", flush=True)

    # modèle final : tout le train, moyenne sur 3 graines
    preds = []
    for seed in range(3):
        Ftr, Fte = build(F, L, TXT, y, Ft, Lt, TXTt, seed)
        preds.append(ensemble_predict(Ftr, y, Fte, seed))
    logp = np.clip(np.mean(preds, axis=0), 0, None)
    rev = np.round(10 ** logp.astype(np.float64) - 1, -1).astype(np.int64)
    out = sys.argv[1]
    open(out, "w").write(", ".join(str(v) for v in rev))
    print("written", out, len(rev), flush=True)
