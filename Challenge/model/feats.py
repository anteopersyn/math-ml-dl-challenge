import ast
import os
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


DATE_FIX = [("The Birth of a Nation", "2/8/15"), ("20,000 Leagues Under the Sea", "12/24/16")]


def load():
    X = pd.read_csv(f"{DATA}/challenge_train_features.csv", index_col=0)
    y = pd.read_csv(f"{DATA}/challenge_train_revenue.csv", index_col=0)["revenue"]
    T = pd.read_csv(f"{DATA}/challenge_test_features.csv", index_col=0)
    return X, np.log10(1 + y.values), T


def split(s):
    if not isinstance(s, str):
        return []
    return [v.strip() for v in s.split(",") if v.strip() and v.strip() not in ("Jr.", "Sr.")]


def parse_crew(s):
    try:
        return ast.literal_eval(s) if isinstance(s, str) else []
    except Exception:
        return []


def lists(df):
    crew = df["crew"].apply(parse_crew)
    return {
        "genre": df["genre"].apply(split),
        "company": df["company"].apply(split),
        "country": df["country"].apply(split),
        "cast": df["cast"].apply(split),
        "cast3": df["cast"].apply(lambda s: split(s)[:3]),
        "keywords": df["keywords"].apply(split),
        "director": crew.apply(lambda l: [p["name"] for p in l if p["job"] == "Director"]),
        "producer": crew.apply(lambda l: [p["name"] for p in l if "Producer" in p["job"]]),
        "writer": crew.apply(lambda l: [p["name"] for p in l if p["job"] in ("Screenplay", "Writer", "Novel", "Story")]),
        "composer": crew.apply(lambda l: [p["name"] for p in l if p["job"] == "Original Music Composer"]),
        "dop": crew.apply(lambda l: [p["name"] for p in l if p["job"] == "Director of Photography"]),
        "crew_all": crew,
        "collection": df["collection"].apply(lambda s: [s] if isinstance(s, str) else []),
        "language": df["language"].apply(lambda s: [s]),
    }


def base_features(df):
    """Features sans cible : ne dépendent que de la ligne elle-même."""
    L = lists(df)
    f = pd.DataFrame(index=df.index)
    b = df["budget"].astype(float)
    f["budget_log"] = np.log10(b.where(b > 0))  # NaN si budget inconnu -> géré nativement par xgboost
    f["budget_zero"] = (b == 0).astype(int)
    f["budget_tiny"] = ((b > 0) & (b < 1000)).astype(int)  # budget exprimé en millions -> revenu souvent aussi
    f["pop_log"] = np.log10(df["popularity_score"])
    f["length"] = df["length"].replace(0, np.nan)
    d = pd.to_datetime(df["date"], format="%m/%d/%y")
    d = d.where(d.dt.year <= 2020, d - pd.DateOffset(years=100))
    # films antérieurs à 1920 que la règle précédente place à tort dans les années 2000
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
    f["lang_en"] = (df["language"] == "en").astype(int)
    f["title_len"] = df["title"].str.len()
    f["summary_words"] = df["summary"].fillna("").str.split().apply(len)
    for k in ["genre", "company", "country", "cast", "keywords", "director", "producer", "writer"]:
        f[f"n_{k}"] = L[k].apply(len)
    f["n_crew"] = L["crew_all"].apply(len)
    f["us_only"] = L["country"].apply(lambda l: int(l == ["US"]))
    f["has_us"] = L["country"].apply(lambda l: int("US" in l))
    jobs = L["crew_all"].apply(lambda l: {p["job"] for p in l})
    for j in ["Visual Effects Supervisor", "Stunt Coordinator", "Casting", "Editor", "Novel", "Original Music Composer"]:
        f["job_" + j.replace(" ", "_")] = jobs.apply(lambda s: int(j in s))
    genres = ["Drama", "Comedy", "Thriller", "Action", "Romance", "Crime", "Adventure", "Horror", "Science Fiction",
              "Family", "Fantasy", "Mystery", "Animation", "History", "Music", "War", "Documentary", "Western", "Foreign"]
    for g in genres:
        f["g_" + g.replace(" ", "_")] = L["genre"].apply(lambda l: int(g in l))
    return f, L


class TargetEncoder:
    """Encodage cible lissé pour colonnes multi-valeurs (moyenne / max des entités connues).
    Ajusté uniquement sur les lignes d'entraînement passées à fit."""

    def __init__(self, keys, m=5, min_count=2):
        self.keys, self.m, self.min_count = keys, m, min_count

    def fit(self, L, y, resid=None):
        tgt = y if resid is None else resid
        self.prior = tgt.mean()
        self.stats = {}
        for k in self.keys:
            s, c = {}, {}
            for lst, t in zip(L[k], tgt):
                for v in set(lst):
                    s[v] = s.get(v, 0) + t
                    c[v] = c.get(v, 0) + 1
            self.stats[k] = {v: ((s[v] + self.m * self.prior) / (c[v] + self.m), c[v]) for v in s if c[v] >= self.min_count}
        return self

    def transform(self, L):
        out = {}
        for k in self.keys:
            st = self.stats[k]
            vals = L[k].apply(lambda l: [st[v][0] for v in l if v in st])
            cnts = L[k].apply(lambda l: [st[v][1] for v in l if v in st])
            out[f"te_{k}_mean"] = vals.apply(lambda v: np.mean(v) if v else np.nan)
            out[f"te_{k}_max"] = vals.apply(lambda v: np.max(v) if v else np.nan)
            out[f"te_{k}_cnt"] = cnts.apply(lambda v: np.sum(v) if v else 0)
        return pd.DataFrame(out, index=L[self.keys[0]].index)


def te_features(L_tr, y_tr, L_te, keys, m=5, inner_folds=5, seed=0):
    """Encodage out-of-fold sur le train (pour éviter la fuite), encodage plein sur la partie évaluée."""
    from sklearn.model_selection import KFold
    idx = L_tr[keys[0]].index
    oof = []
    for a, b in KFold(inner_folds, shuffle=True, random_state=seed).split(idx):
        La = {k: L_tr[k].iloc[a] for k in keys}
        Lb = {k: L_tr[k].iloc[b] for k in keys}
        oof.append(TargetEncoder(keys, m).fit(La, y_tr[a]).transform(Lb))
    tr = pd.concat(oof).loc[idx]
    te = TargetEncoder(keys, m).fit(L_tr, y_tr).transform(L_te)
    return tr, te
