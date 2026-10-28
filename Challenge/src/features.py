"""Chargement des données et construction des variables.

Deux familles de variables :
- fixes (n'utilisent pas le revenu) : calculées une fois sur train + test -> `fixed_features()` ;
- encodées avec la cible : recalculées dans chaque fold, hors-fold sur la partie entraînement pour éviter
  toute fuite -> `fold_features()`.
Les films sont repérés par l'index des CSV : train 0-1999, test 2000-2499.
"""
import ast
import os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
URL = "https://edouardpauwels.fr/MLM2DSSS/"

# deux films antérieurs à 1920 que la règle « année > 2020 -> -100 ans » place à tort dans les années 2000
DATE_FIX = [("The Birth of a Nation", "2/8/15"), ("20,000 Leagues Under the Sea", "12/24/16")]
GENRES = ["Drama", "Comedy", "Thriller", "Action", "Romance", "Crime", "Adventure", "Horror", "Science Fiction",
          "Family", "Fantasy", "Mystery", "Animation", "History", "Music", "War", "Documentary", "Western", "Foreign"]
JOBS = ["Visual Effects Supervisor", "Stunt Coordinator", "Casting", "Editor", "Novel", "Original Music Composer"]
# rôles dont on compte le nombre d'apparitions dans les données (notoriété « sans cible »)
COUNT_ROLES = ["director", "producer", "writer", "composer", "dop"]
# rôles dont on encode la notoriété (résidu moyen de leurs films)
STAR_ROLES = ["cast3", "director", "writer", "producer", "composer", "dop", "cast5", "keywords", "collection"]


# ------------------------------------------------------------------------------------------------ données
def _read(name):
    path = os.path.join(DATA, name)
    return pd.read_csv(path if os.path.exists(path) else URL + name, index_col=0)


def load():
    """X (train), y = log10(1 + revenu), T (test). Lit Challenge/data/ s'il existe, sinon télécharge."""
    X = _read("challenge_train_features.csv")
    y = _read("challenge_train_revenue.csv")["revenue"].values
    T = _read("challenge_test_features.csv")
    return X, np.log10(1 + y), T


def _split(s):
    if not isinstance(s, str):
        return []
    return [v.strip() for v in s.split(",") if v.strip() and v.strip() not in ("Jr.", "Sr.")]


def _crew(s):
    try:
        return ast.literal_eval(s) if isinstance(s, str) else []
    except Exception:
        return []


def entity_lists(df):
    """Listes d'entités par film (genres, sociétés, acteurs, métiers de l'équipe, ...)."""
    crew = df["crew"].apply(_crew)
    cast = df["cast"].apply(_split)
    return {
        "genre": df["genre"].apply(_split),
        "company": df["company"].apply(_split),
        "country": df["country"].apply(_split),
        "cast": cast,
        "cast3": cast.apply(lambda l: l[:3]),
        "cast5": cast.apply(lambda l: l[:5]),
        "keywords": df["keywords"].apply(_split),
        "director": crew.apply(lambda l: [p["name"] for p in l if p["job"] == "Director"]),
        "producer": crew.apply(lambda l: [p["name"] for p in l if "Producer" in p["job"]]),
        "writer": crew.apply(lambda l: [p["name"] for p in l if p["job"] in ("Screenplay", "Writer", "Novel", "Story")]),
        "composer": crew.apply(lambda l: [p["name"] for p in l if p["job"] == "Original Music Composer"]),
        "dop": crew.apply(lambda l: [p["name"] for p in l if p["job"] == "Director of Photography"]),
        "crew_all": crew,
        "collection": df["collection"].apply(lambda s: [s] if isinstance(s, str) else []),
        "language": df["language"].apply(lambda s: [s]),
    }


# ------------------------------------------------------------------------------------------------ variables fixes
def base_features(df, L):
    """Variables tirées de la ligne seule : budget, popularité, date, indicateurs, tailles, métiers, genres."""
    f = pd.DataFrame(index=df.index)
    b = df["budget"].astype(float)
    f["budget_log"] = np.log10(b.where(b > 0))  # NaN si budget inconnu
    f["budget_zero"] = (b == 0).astype(int)
    f["budget_tiny"] = ((b > 0) & (b < 1000)).astype(int)  # budget exprimé en millions -> revenu souvent aussi
    f["pop_log"] = np.log10(df["popularity_score"])
    f["length"] = df["length"].replace(0, np.nan)
    d = pd.to_datetime(df["date"], format="%m/%d/%y")
    d = d.where(d.dt.year <= 2020, d - pd.DateOffset(years=100))
    for title, raw in DATE_FIX:
        m = (df["title"] == title) & (df["date"] == raw)
        d[m] = d[m] - pd.DateOffset(years=100)
    f["year"] = d.dt.year
    f["month"] = d.dt.month
    f["dow"] = d.dt.dayofweek
    f["doy"] = d.dt.dayofyear
    f["budget_per_year"] = f["budget_log"] - 0.01 * (f["year"] - 2000)
    f["pop_x_budget"] = f["pop_log"] + f["budget_log"].fillna(5)
    f["has_collection"] = df["collection"].notna().astype(int)
    f["has_webpage"] = df["webpage"].notna().astype(int)
    for k in ["genre", "company", "country", "cast", "keywords", "director", "producer", "writer"]:
        f[f"n_{k}"] = L[k].apply(len)
    f["n_crew"] = L["crew_all"].apply(len)
    f["has_us"] = L["country"].apply(lambda l: int("US" in l))
    jobs = L["crew_all"].apply(lambda l: {p["job"] for p in l})
    for j in JOBS:
        f["job_" + j.replace(" ", "_")] = jobs.apply(lambda s: int(j in s))
    for g in GENRES:
        f["g_" + g.replace(" ", "_")] = L["genre"].apply(lambda l: int(g in l))
    return f


def fixed_features(X, T, L):
    """Variables sans cible, calculées sur train + test (comptages et rangs, jamais le revenu)."""
    A = pd.concat([X, T])
    F = base_features(A, L)
    # rang (percentile) de la popularité et du budget parmi les films de la même année
    F["pop_rank_year"] = F.groupby("year")["pop_log"].rank(pct=True)
    F["budget_rank_year"] = F.groupby("year")["budget_log"].rank(pct=True)
    # nombre de personnes pour les 15 métiers les plus fréquents (choisis sur le train)
    jobs = L["crew_all"].apply(lambda l: [p["job"] for p in l])
    top = pd.Series([j for l in jobs.loc[X.index] for j in set(l)]).value_counts().index[:15]
    for j in top:
        F["jc_" + j.replace(" ", "_")] = jobs.apply(lambda l, j=j: l.count(j))
    # nombre d'autres films (train + test) du réalisateur, des producteurs, scénaristes, compositeur, chef op.
    for role in COUNT_ROLES:
        cnt = Counter(e for l in L[role] for e in set(l))
        v = L[role].apply(lambda l: [cnt[e] - 1 for e in l])
        F[f"nc_{role}_max"] = v.apply(lambda a: np.max(a) if a else np.nan)
        F[f"nc_{role}_mean"] = v.apply(lambda a: np.mean(a) if a else np.nan)
    return F


# ------------------------------------------------------------------------------------------------ encodages cible
class TargetEncoder:
    """Encodage cible lissé de colonnes multi-valeurs : (somme + m * moyenne globale) / (n + m) par entité,
    puis moyenne / max sur les entités connues du film. center=True : écart à la moyenne globale."""

    def __init__(self, L, keys, m, min_count, center=False, count=False, name="te_{k}_{a}"):
        self.L, self.keys, self.m, self.min_count = L, keys, m, min_count
        self.center, self.count, self.name = center, count, name

    def fit(self, idx, t):
        self.prior = float(np.mean(t))
        self.stats = {}
        for k in self.keys:
            s, c = {}, {}
            for lst, v in zip(self.L[k].loc[idx], t):
                for e in set(lst):
                    s[e] = s.get(e, 0.0) + v
                    c[e] = c.get(e, 0) + 1
            self.stats[k] = {e: ((s[e] + self.m * self.prior) / (c[e] + self.m), c[e])
                             for e in s if c[e] >= self.min_count}
        return self

    def transform(self, idx):
        out = {}
        shift = self.prior if self.center else 0.0
        for k in self.keys:
            st = self.stats[k]
            rows = [[(st[e][0] - shift, st[e][1]) for e in lst if e in st] for lst in self.L[k].loc[idx]]
            out[self.name.format(k=k, a="mean")] = [np.mean([x[0] for x in r]) if r else np.nan for r in rows]
            out[self.name.format(k=k, a="max")] = [max(x[0] for x in r) if r else np.nan for r in rows]
            if self.count:
                out[self.name.format(k=k, a="cnt")] = [sum(x[1] for x in r) if r else 0 for r in rows]
        return pd.DataFrame(out, index=idx)


def oof_encode(make, tr_idx, t, ev_idx, seed):
    """Encodage hors-fold (5 folds internes) sur les lignes d'entraînement, ajusté sur tout tr pour l'évaluation."""
    tr_idx = pd.Index(tr_idx)
    parts = [make().fit(tr_idx[a], t[a]).transform(tr_idx[b])
             for a, b in KFold(5, shuffle=True, random_state=seed).split(tr_idx)]
    return pd.concat(parts).loc[tr_idx], make().fit(tr_idx, t).transform(ev_idx)


def text_of(df):
    return (df["keywords"].fillna("").str.replace(",", " ") + " " + df["summary"].fillna("") + " "
            + df["genre"].fillna("").str.replace(",", " "))


def ridge_text(txt_tr, y_tr, txt_ev, seed):
    """Ridge sur TF-IDF (mots-clés + résumé + genres), empilée hors-fold."""
    v = TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=(1, 2))
    M = v.fit_transform(txt_tr)
    inner = np.zeros(len(y_tr))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(M):
        inner[b] = Ridge(alpha=3).fit(M[a], y_tr[a]).predict(M[b])
    return inner, Ridge(alpha=3).fit(M, y_tr).predict(v.transform(txt_ev))


def base_design(F):
    """Ridge de base pour la notoriété : budget, popularité, année et quelques interactions."""
    b = F["budget_log"].fillna(0).values
    p = F["pop_log"].values
    yr = (F["year"].values - 2000) / 20
    return np.column_stack([b, b ** 2, F["budget_zero"].values, F["budget_tiny"].values, p, p ** 2, p ** 3, yr, yr ** 2,
                            b * p, b * yr, p * yr, np.clip(p - 1, 0, None), np.clip(b - 7, 0, None)])


def base_resid(F_tr, y_tr, seed, clip=-2.0):
    """Résidu hors-fold de la ridge de base (= revenu non expliqué par budget / popularité / année), écrêté à -2."""
    D = base_design(F_tr)
    r = np.zeros(len(y_tr))
    for a, b in KFold(5, shuffle=True, random_state=100 + seed).split(D):
        r[b] = y_tr[b] - Ridge(alpha=1.0).fit(D[a], y_tr[a]).predict(D[b])
    return np.clip(r, clip, None)


class Data:
    """Données chargées une fois : X, y, T, listes d'entités, variables fixes et texte (train + test)."""

    def __init__(self):
        self.X, self.y, self.T = load()
        A = pd.concat([self.X, self.T])
        assert A.index.is_unique
        self.L = entity_lists(A)
        self.F = fixed_features(self.X, self.T, self.L)
        self.txt = text_of(A)

    def fold_features(self, tr_idx, y_tr, ev_idx, seed):
        """Matrices (entraînement, évaluation) : variables fixes + encodages cible calculés sur tr uniquement.
        - te_company_* / te_language_* : revenu moyen lissé de la société / de la langue (m = 5, >= 2 films) ;
        - ridge_text : ridge TF-IDF empilée ;
        - st_<rôle>_*_r : notoriété = résidu moyen (budget/popularité/année déduits) des films de la personne,
          pour 9 rôles (m = 20, entités vues une seule fois gardées)."""
        Ftr, Fev = self.F.loc[tr_idx].copy(), self.F.loc[ev_idx].copy()
        a, b = oof_encode(lambda: TargetEncoder(self.L, ["company", "language"], m=5, min_count=2, count=True),
                          tr_idx, y_tr, ev_idx, seed)
        Ftr, Fev = pd.concat([Ftr, a], axis=1), pd.concat([Fev, b], axis=1)
        Ftr["ridge_text"], Fev["ridge_text"] = ridge_text(self.txt.loc[tr_idx], y_tr, self.txt.loc[ev_idx], seed)
        r = base_resid(self.F.loc[tr_idx], y_tr, seed)
        a, b = oof_encode(lambda: TargetEncoder(self.L, STAR_ROLES, m=20, min_count=1, center=True,
                                                name="st_{k}_{a}_r"), tr_idx, r, ev_idx, seed)
        return pd.concat([Ftr, a], axis=1), pd.concat([Fev, b], axis=1)
