"""Stage 4 fidelity check: score each fold's synthetic crops with that fold's real-only CNN (seed 0)
and compare with real training crops of the same conditioning class. If the classifier does not
recognise synthetic Present crops as Present, a null augmentation result says little.
    py synth_fidelity.py      -> results/synth_fidelity.json"""
import json

import numpy as np
import torch

from pcgm.cv import DEV, Unit, build
from pcgm.data import CROP, save_json
from pcgm.ldm import SYN_DIR, crop_classes, load_synth
from pcgm.paths import RESULTS, RUNS
from run import EXPS

NAMES = {0: "Absent", 1: "Unknown", 2: "Present I/VI", 3: "Present II/VI", 4: "Present III/VI"}


@torch.no_grad()
def probs(model, X, bs=256):
    out = []
    for s in range(0, len(X), bs):
        with torch.autocast(DEV, torch.bfloat16):
            out.append(model(torch.from_numpy(X[s:s + bs]).to(DEV)).float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def main():
    res = {}
    for fold in range(5):
        u = Unit("cnn", EXPS["cnn"], fold, 0)
        model = build(EXPS["cnn"]).to(DEV)
        model.load_state_dict(torch.load(RUNS / "cnn" / "s0" / f"f{fold}" / "model.pt", map_location=DEV))
        model.eval()
        X, _ = load_synth(fold, u.mu, u.sd)
        cond = np.load(SYN_DIR / f"f{fold}" / "synth.npz")["cond"]
        ps = probs(model, X)
        Rt = u.R[u.R.patient.isin(u.tr)].reset_index(drop=True)
        cls = crop_classes(u.P, Rt)
        rng = np.random.default_rng(fold)
        real = {}
        for k in NAMES:
            recs = list(Rt.rec[cls == k])
            if not recs:
                continue
            Xr = np.stack([u.feats.crop(recs[i], rng)[0] for i in rng.integers(0, len(recs), 500)])
            real[k] = probs(model, np.nan_to_num((Xr - u.mu) / u.sd, nan=0.0).astype(np.float32))
        res[f"fold{fold}"] = {
            NAMES[k]: dict(synthetic_mean_p=dict(zip("PUA", ps[cond == k].mean(0).round(3).tolist())) if (cond == k).any() else None,
                           real_train_mean_p=dict(zip("PUA", real[k].mean(0).round(3).tolist())) if k in real else None,
                           n_synthetic=int((cond == k).sum()))
            for k in NAMES}
    # mean over folds of p(intended class)
    summ = {}
    for k, name in NAMES.items():
        tgt = "A" if k == 0 else "U" if k == 1 else "P"
        syn = [r[name]["synthetic_mean_p"][tgt] for r in res.values() if r[name]["synthetic_mean_p"]]
        rea = [r[name]["real_train_mean_p"][tgt] for r in res.values() if r[name]["real_train_mean_p"]]
        summ[name] = dict(target=tgt, synthetic=round(float(np.mean(syn)), 3) if syn else None,
                          real=round(float(np.mean(rea)), 3) if rea else None)
    res["summary_mean_p_of_intended_class"] = summ
    save_json(RESULTS / "synth_fidelity.json", res)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
