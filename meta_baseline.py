"""Confound check: murmur prediction from metadata only (no audio), on the same units and scorer.
Features: age group, sex, height, weight, pregnancy, campaign, number of recordings, which sites were
recorded, total and mean recording duration.   py meta_baseline.py"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pcgm.data import load_tables, save_json, unit_split
from pcgm.paths import LOCS, RUNS
from pcgm.score import decide, fit_thresholds, weighted_acc


def features(P, R):
    g = R.groupby("patient")
    X = pd.DataFrame(index=P.patient)
    X["n_recs"] = g.size()
    X["dur_total"] = g.dur.sum()
    X["dur_mean"] = g.dur.mean()
    for l in LOCS:
        X[f"loc_{l}"] = R.assign(v=R["loc"] == l).groupby("patient").v.any().astype(float)
    Pi = P.set_index("patient")
    for a in ["Neonate", "Infant", "Child", "Adolescent", "Young Adult"]:
        X[f"age_{a}"] = (Pi.Age == a).astype(float)
    X["female"] = (Pi.Sex == "Female").astype(float)
    X["pregnant"] = Pi["Pregnancy status"].astype(str).eq("True").astype(float)
    X["cc2015"] = (Pi.Campaign == "CC2015").astype(float)
    X["height"] = pd.to_numeric(Pi.Height, errors="coerce")
    X["weight"] = pd.to_numeric(Pi.Weight, errors="coerce")
    X["height_missing"] = X.height.isna().astype(float)
    X["weight_missing"] = X.weight.isna().astype(float)
    return X


def main():
    P, R = load_tables()
    X = features(P, R)
    y = P.set_index("patient").y
    for seed in range(5):
        for fold in range(5):
            out = RUNS / "meta" / f"s{seed}" / f"f{fold}" / "pred.json"
            tr, va, te = unit_split(P, fold, seed)
            Xtr = X.loc[tr]
            med = Xtr.median()
            f = lambda ids: X.loc[ids].fillna(med).values
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
            clf.fit(f(tr), y.loc[tr])
            pv, pt = clf.predict_proba(f(va)), clf.predict_proba(f(te))   # columns = classes 0,1,2 = P,U,A
            tp, tu = fit_thresholds(pv, y.loc[va].values)
            yhat = decide(pt, tp, tu)
            save_json(out, dict(exp="meta", fold=fold, seed=seed, thresholds=[tp, tu], pids=te,
                                prob=pt.round(6).tolist(), yhat=yhat.tolist(),
                                val_wacc=weighted_acc(y.loc[va].values, decide(pv, tp, tu)),
                                test_wacc_fast=weighted_acc(y.loc[te].values, yhat),
                                coef={c: dict(zip(X.columns, row)) for c, row in
                                      zip("PUA", np.round(clf[-1].coef_, 3).tolist())}))
    print("meta baseline written")


if __name__ == "__main__":
    main()
