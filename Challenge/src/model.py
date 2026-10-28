"""Modèle final (output_22) : hurdle à base de CatBoost, cible y = log10(1 + revenu).

    prédiction = p * niveau_junk + (1 - p) * régresseur

- « junk » = revenu < 1 000 $ (y < 3) : ~1,4 % des films du train mais ~35 % de l'erreur ;
- p = P(junk) = 0.45 * CatBoostClassifier + 0.55 * logistique (taux de junk par entité + 7 variables) ;
- niveau_junk = petite ridge (budget minuscule / nul, popularité, année) ajustée sur les films junk ;
- régresseur = moyenne de 3 CatBoostRegressor entraînés sur les films non junk.
Chaque prédiction est moyennée sur 3 graines d'encodage (CV) / 9 graines (test), car les encodages cible varient.

Usage (depuis Challenge/src) :
    python model.py                       # CV 5 folds x 3 répétitions (~0.6426) puis prédictions test
    python model.py --skip-cv out.txt     # prédictions test seulement, écrites dans out.txt
Variable d'environnement THREADS : nombre de threads CatBoost (défaut : tous les cœurs).
"""
import os
import sys
import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

from features import Data, TargetEncoder, oof_encode

THREADS = int(os.environ.get("THREADS", os.cpu_count()))
JUNK = 3.0  # y < 3  <=>  revenu < 1 000 $
W_LOGIT = 0.55  # poids de la logistique dans p (le reste : CatBoostClassifier)
JUNK_ROLES = ["director", "cast3", "producer", "writer", "collection", "keywords", "company", "cast5", "dop",
              "composer", "country", "language"]
LOGIT_COLS = ["budget_zero", "budget_tiny", "pop_log", "year", "n_crew", "n_cast", "n_keywords"]
LEVEL_COLS = ["budget_tiny", "budget_zero", "pop_log", "year"]
CLF = dict(iterations=500, depth=3, learning_rate=0.03, l2_leaf_reg=10)
REG = [dict(iterations=1500, learning_rate=0.03, depth=5, l2_leaf_reg=40, border_count=48,
            bootstrap_type="Bayesian", bagging_temperature=0.5, random_strength=rs) for rs in (1, 2, 3)]
N_ENC = 3  # graines d'encodage par fold


def _standardize(A, B):
    mu, sd = A.mean(0), A.std(0) + 1e-9
    return (A - mu) / sd, (B - mu) / sd


def fit_predict(data, Ftr, ytr, Fev, seed):
    """Entraîne le hurdle sur (Ftr, ytr) et prédit log10(1 + revenu) pour Fev."""
    j = ytr < JUNK
    cb = dict(thread_count=THREADS, verbose=0, allow_writing_files=False)

    # 1) probabilité d'être junk
    p_cat = CatBoostClassifier(**CLF, random_seed=seed, **cb).fit(Ftr, j).predict_proba(Fev)[:, 1]
    ta, tb = oof_encode(lambda: TargetEncoder(data.L, JUNK_ROLES, m=20, min_count=1, center=True),
                        Ftr.index, j.astype(float), Fev.index, seed)
    A = np.column_stack([ta.values, Ftr[LOGIT_COLS].values])
    B = np.column_stack([tb.values, Fev[LOGIT_COLS].values])
    med = np.nanmedian(A, axis=0)
    A, B = _standardize(np.where(np.isnan(A), med, A), np.where(np.isnan(B), med, B))
    p_log = LogisticRegression(C=0.1, max_iter=3000).fit(A, j).predict_proba(B)[:, 1]
    p = (1 - W_LOGIT) * p_cat + W_LOGIT * p_log

    # 2) niveau prédit pour un film junk
    A, B = _standardize(np.nan_to_num(Ftr[LEVEL_COLS].values[j]), np.nan_to_num(Fev[LEVEL_COLS].values))
    level = np.clip(Ridge(alpha=1).fit(A, ytr[j]).predict(B), 0, JUNK)

    # 3) régresseur sur les films non junk
    mu = np.mean([CatBoostRegressor(**prm, random_seed=seed * 100, **cb).fit(Ftr[~j], ytr[~j]).predict(Fev)
                  for prm in REG], axis=0)
    return p * level + (1 - p) * mu


def predict(data, tr_idx, y_tr, ev_idx, seeds):
    """Moyenne des prédictions sur plusieurs graines d'encodage."""
    out = []
    for s in seeds:
        Ftr, Fev = data.fold_features(tr_idx, y_tr, ev_idx, s)
        out.append(fit_predict(data, Ftr, y_tr, Fev, s))
    return np.mean(out, axis=0)


def cross_validate(data):
    """CV 5 folds x 3 répétitions ; renvoie les prédictions hors-fold (3 x 2000) et la MSLE de chaque répétition."""
    idx, y = data.X.index, data.y
    oof = np.zeros((3, len(y)))
    for rep in range(3):
        for tr, va in KFold(5, shuffle=True, random_state=rep).split(idx):
            oof[rep, va] = predict(data, idx[tr], y[tr], idx[va], [rep + 10 * b for b in range(N_ENC)])
        print(f"rep {rep} : MSLE {np.mean((np.clip(oof[rep], 0, None) - y) ** 2):.4f}", flush=True)
    scores = np.mean((np.clip(oof, 0, None) - y) ** 2, axis=1)
    return oof, scores


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = args[0] if args else os.path.join("..", "output", "predictions.txt")
    t0 = time.time()
    data = Data()
    if "--skip-cv" not in sys.argv:
        _, scores = cross_validate(data)
        print(f"CV : {scores.mean():.4f} ({' / '.join(f'{s:.4f}' for s in scores)})  {time.time() - t0:.0f}s",
              flush=True)
    logp = predict(data, data.X.index, data.y, data.T.index, range(3 * N_ENC))
    rev = np.round(10 ** np.clip(logp, 0, None).astype(np.float64) - 1, -1).astype(np.int64)
    with open(out, "w") as f:
        f.write(", ".join(str(v) for v in rev))
    print(f"écrit {out} ({len(rev)} films)  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
