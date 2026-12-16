import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .paths import DATA, FEAT, LOCS, MURMUR

CROP = 400   # 4 s at 100 frames/s
HOP = 200


def load_tables():
    P = pd.read_csv(DATA / "patients.csv", dtype={"patient": str, "group": str})
    R = pd.read_csv(DATA / "recordings.csv", dtype={"patient": str})
    P["y"] = P.Murmur.map({c: i for i, c in enumerate(MURMUR)})
    R["y"] = R.rec_label.map({c: i for i, c in enumerate(MURMUR)})
    R["loc_id"] = R["loc"].map({l: i for i, l in enumerate(LOCS)})
    return P, R


def unit_split(P, fold, seed):
    """Patient ids for one (fold, seed) unit. fold='tune' evaluates on the tuning split, which no
    reported number uses. The inner validation split (early stopping, thresholds) depends on the
    fold only, so every model and seed sees identical train/val/test patients for a given fold, and
    the stage-4 generator can be trained without the inner validation patients."""
    if fold == "tune":
        test, pool, extra = P[P.split == "tune"], P[P.split == "cv"], P.iloc[:0]
        k = 99
    else:
        test = P[(P.split == "cv") & (P.fold == fold)]
        pool = P[(P.split == "cv") & (P.fold != fold)]
        extra = P[P.split == "tune"]          # tuning patients may train, never test
        k = fold
    sgk = StratifiedGroupKFold(6, shuffle=True, random_state=1000 * k)
    vi = next(sgk.split(pool, pool.Murmur, pool.group))[1]
    val = pool.iloc[vi]
    train = pd.concat([pool.drop(pool.index[vi]), extra])
    assert not (set(train.group) & set(test.group)) and not (set(val.group) & set(test.group))
    assert not (set(train.group) & set(val.group))
    return list(train.patient), list(val.patient), list(test.patient)


class Feats:
    """All per-recording features of one kind held in RAM as float32 (F, T) arrays."""

    def __init__(self, kind, recs):
        self.x = {r: np.load(FEAT / kind / f"{r}.npy") for r in recs}

    def norm_stats(self, recs):
        n = sum(self.x[r].shape[1] for r in recs)
        s1 = sum(self.x[r].sum(1, dtype=np.float64) for r in recs)
        s2 = sum((self.x[r].astype(np.float64) ** 2).sum(1) for r in recs)
        mu = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0)) + 1e-5
        return mu[:, None].astype(np.float32), sd[:, None].astype(np.float32)

    def crop(self, r, rng, n=CROP):
        x = self.x[r]
        T = x.shape[1]
        if T <= n:
            return np.pad(x, ((0, 0), (0, n - T)), constant_values=np.nan), T
        s = rng.integers(0, T - n + 1)
        return x[:, s:s + n], n

    def windows(self, r, n=CROP, hop=HOP):
        x = self.x[r]
        T = x.shape[1]
        if T <= n:
            return [np.pad(x, ((0, 0), (0, n - T)), constant_values=np.nan)]
        starts = list(range(0, T - n + 1, hop))
        if starts[-1] + n < T:
            starts.append(T - n)
        return [x[:, s:s + n] for s in starts]


def to_patient(R_sub, rec_prob):
    """Recording probabilities (n_rec, 3) -> patient probabilities [P, U, A] (rows sum to 1).
    p_P = max over sites (a murmur need only be audible at one), p_U and p_A = mean over sites."""
    df = pd.DataFrame(rec_prob, columns=["P", "U", "A"])
    df["patient"] = R_sub.patient.values
    g = df.groupby("patient", sort=False).agg(P=("P", "max"), U=("U", "mean"), A=("A", "mean"))
    p = g[["P", "U", "A"]].values
    return list(g.index), p / p.sum(1, keepdims=True)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)
