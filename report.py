"""Score every finished experiment with the official scorer and write results/results.{json,md}.
Per seed: pooled out-of-fold predictions over all 807 CV patients -> one official weighted accuracy.
Table: mean and 95% t-interval across seeds. Comparisons use the same folds, inner splits and seeds:
per-seed paired difference (t-interval) and a patient-level paired bootstrap.
    py report.py [baseline=cnn]"""
import json
import zlib
import sys

import numpy as np
from scipy import stats

from pcgm.data import load_tables, save_json
from pcgm.paths import RESULTS, RUNS
from pcgm.score import check_official, weighted_acc

ORDER = ["meta", "cnn", "ast", "fusion", "cnn_realmix", "cnn_syn", "tcn"]
LABEL = {"meta": "Metadata only (no audio; confound check)", "cnn": "Log-mel CNN, max over sites (baseline)",
         "ast": "AST (AudioSet-pretrained), fine-tuned", "fusion": "CNN + attention fusion over sites",
         "cnn_realmix": "CNN + 25% real minority crops per batch (control)",
         "cnn_syn": "CNN + 25% LDM-synthetic minority crops per batch",
         "tcn": "Causal TCN (streaming)"}


def load(exp, seed):
    fs = sorted((RUNS / exp / f"s{seed}").glob("f[0-4]/pred.json"))
    if len(fs) < 5:
        return None
    pids, prob, yhat = [], [], []
    for f in fs:
        r = json.loads(f.read_text(encoding="utf-8"))
        pids += r["pids"]
        prob += r["prob"]
        yhat += r["yhat"]
    o = np.argsort(pids)
    return np.array(pids)[o], np.array(prob)[o], np.array(yhat)[o]


def ci_t(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def compare(preds, a, b, rng, n_boot=2000):
    common = sorted(s for s in range(5) if (a, s) in preds and (b, s) in preds)
    if not common:
        return None
    n = len(preds[(b, common[0])][0])
    idx = rng.integers(0, n, (n_boot, n))
    d, boot = [], np.zeros(n_boot)
    for s in common:
        pa, y, ya = preds[(a, s)]
        pb, _, yb = preds[(b, s)]
        assert (pa == pb).all()
        d.append(weighted_acc(y, ya) - weighted_acc(y, yb))
        boot += np.array([weighted_acc(y[i], ya[i]) - weighted_acc(y[i], yb[i]) for i in idx]) / len(common)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return dict(seeds=common, delta=ci_t(d), boot_ci=[float(lo), float(hi)], boot_p=float(max(p, 1 / n_boot)))


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "cnn"
    P, _ = load_tables()
    ymap = P.set_index("patient").y
    out, preds = {}, {}
    for exp in ORDER:
        seeds = {}
        for s in range(5):
            got = load(exp, s)
            if got is None:
                continue
            pids, prob, yhat = got
            y = ymap.loc[pids].values
            seeds[s] = check_official(list(pids), y, yhat, prob)
            preds[(exp, s)] = (pids, y, yhat)
        if not seeds:
            continue
        rs = list(seeds.values())
        params = json.loads(next((RUNS / exp).glob("s*/f0/pred.json")).read_text(encoding="utf-8")).get("params")
        out[exp] = dict(label=LABEL[exp], n_seeds=len(seeds), n_patients=len(preds[(exp, next(iter(seeds)))][0]),
                        wacc=ci_t([r["weighted_accuracy"] for r in rs]),
                        wacc_per_seed=[float(r["weighted_accuracy"]) for r in rs], params=params,
                        auroc=ci_t([r["auroc"] for r in rs]),
                        acc_present=ci_t([r["accuracy_classes"]["Present"] for r in rs]),
                        acc_unknown=ci_t([r["accuracy_classes"]["Unknown"] for r in rs]),
                        acc_absent=ci_t([r["accuracy_classes"]["Absent"] for r in rs]))
    for a, b in [(e, base) for e in list(out) if e != base] + [("cnn_syn", "cnn_realmix")]:
        if a in out:
            c = compare(preds, a, b, np.random.default_rng(zlib.crc32(f"{a}|{b}".encode())))  # per-pair stream: reproducible for any subset
            if c:
                out[a]["vs_" + b] = c
    if (base, 0) in preds:
        y_all = preds[(base, 0)][1]
        out["_all_present"] = weighted_acc(y_all, np.zeros_like(y_all))
    save_json(RESULTS / "results.json", out)

    f = lambda m: f"{m[0]:.3f} ± {m[1]:.3f}"
    lines = ["| Model | Params | Weighted acc. (official) | Δ vs baseline, per-seed ± 95% CI [patient bootstrap 95% CI], p | Macro AUROC | Acc. Present / Unknown / Absent |",
             "|---|---|---|---|---|---|"]
    for exp in [e for e in ORDER if e in out]:
        r = out[exp]
        c = r.get("vs_" + base)
        cs = "—" if c is None else f"{c['delta'][0]:+.3f} ± {c['delta'][1]:.3f} [{c['boot_ci'][0]:+.3f}, {c['boot_ci'][1]:+.3f}], p={c['boot_p']:.3f}"
        prm = "—" if not r["params"] else f"{r['params'] / 1e6:.2f} M"
        seeds = "" if r["n_seeds"] == 5 else f" ({r['n_seeds']} seeds)"
        lines.append(f"| {r['label']}{seeds} | {prm} | {f(r['wacc'])} | {cs} | {f(r['auroc'])} | "
                     f"{r['acc_present'][0]:.2f} / {r['acc_unknown'][0]:.2f} / {r['acc_absent'][0]:.2f} |")
    if "_all_present" in out:
        lines.append(f"| Predict 'Present' for everyone | — | {out['_all_present']:.3f} | | | 1.00 / 0.00 / 0.00 |")
    c = out.get("cnn_syn", {}).get("vs_cnn_realmix")
    if c:
        lines += ["", f"Synthetic vs real-crop control (same class mix): Δ {c['delta'][0]:+.3f} ± {c['delta'][1]:.3f} "
                      f"[bootstrap {c['boot_ci'][0]:+.3f}, {c['boot_ci'][1]:+.3f}], p={c['boot_p']:.3f}, seeds {c['seeds']}"]
    (RESULTS / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
