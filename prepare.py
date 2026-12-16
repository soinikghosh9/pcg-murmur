"""Verify CirCor v1.0.3, decode recordings to float32 .npy, build log-mel features,
fixed patient-level splits, and the leakage audit.  Run once:  py prepare.py
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from sklearn.model_selection import StratifiedGroupKFold

from pcgm.paths import DATA, FEAT, FS, RAW, raw_dir

MEL = dict(sample_rate=FS, n_fft=256, win_length=100, hop_length=40, f_min=20.0, f_max=2000.0, n_mels=64)


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root):
    sums = {}
    for line in (RAW / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        sums[name.strip()] = h
    bad = [n for n, h in sums.items() if not (root / n).exists() or sha256(root / n) != h]
    print(f"checksums: {len(sums) - len(bad)}/{len(sums)} files match SHA256SUMS.txt")
    if bad:
        sys.exit(f"mismatch or missing: {bad[:5]}")


def parse_patient(txt):
    lines = txt.read_text().splitlines()
    pid, nloc, fs = lines[0].split()[:3]
    recs = [l.split() for l in lines[1:1 + int(nloc)]]
    meta = {}
    for l in lines:
        if l.startswith("#") and ":" in l:
            k, v = l[1:].split(":", 1)
            meta[k.strip()] = v.strip()
    return pid, int(fs), recs, meta


def groups_from_additional_id(pats):
    parent = {p: p for p in pats}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p, m in pats.items():
        a = m.get("Additional ID", "nan")
        if a not in ("nan", "") and a in parent:
            parent[find(a)] = find(p)
    return {p: find(p) for p in pats}


def main():
    root = raw_dir()
    verify(root)
    tdir = root / "training_data"
    mel = torchaudio.transforms.MelSpectrogram(**MEL, power=2.0)
    (FEAT / "wav").mkdir(parents=True, exist_ok=True)
    (FEAT / "mel").mkdir(parents=True, exist_ok=True)

    pats, rows, hashes = {}, [], defaultdict(list)
    for txt in sorted(tdir.glob("*.txt")):
        pid, fs, recs, meta = parse_patient(txt)
        pats[pid] = meta
        mloc = set(meta.get("Murmur locations", "nan").split("+"))
        for loc, hea, wav, _tsv in recs:
            hea_fs = int((tdir / hea).read_text().split()[2])
            x, sr = sf.read(tdir / wav, dtype="float32")
            assert sr == fs == hea_fs == FS, (wav, sr, fs, hea_fs)
            rid = wav[:-4]
            np.save(FEAT / "wav" / f"{rid}.npy", x)
            m = torch.log(mel(torch.from_numpy(x)) + 1e-8).numpy().astype(np.float32)
            np.save(FEAT / "mel" / f"{rid}.npy", m)
            hashes[hashlib.sha256(x.tobytes()).hexdigest()].append(pid)
            mur = meta["Murmur"]
            rec_label = {"Present": "Present" if loc in mloc else "Absent", "Unknown": "Unknown"}.get(mur, "Absent")
            rows.append(dict(rec=rid, patient=pid, loc=loc, dur=len(x) / FS, rec_label=rec_label))

    recs = pd.DataFrame(rows)
    pdf = pd.DataFrame([{"patient": p, **m} for p, m in pats.items()])
    group = groups_from_additional_id(pats)
    pdf["group"] = pdf.patient.map(group)

    # fixed splits: tune split (never reported) + 5 patient-level CV folds, grouped by Additional ID
    y = pdf.Murmur.values
    g = pdf.group.values
    tune_idx = next(StratifiedGroupKFold(7, shuffle=True, random_state=7).split(pdf, y, g))[1]
    pdf["split"] = "cv"
    pdf.loc[tune_idx, "split"] = "tune"
    cv = pdf[pdf.split == "cv"]
    pdf["fold"] = -1
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=2022).split(cv, cv.Murmur, cv.group)):
        pdf.loc[cv.index[te], "fold"] = k

    # leakage audit
    dup = {h: ps for h, ps in hashes.items() if len(set(ps)) > 1}
    grp_folds = pdf.groupby("group").agg(n=("patient", "size"), folds=("fold", "nunique"), splits=("split", "nunique"))
    audit = dict(
        patients=len(pdf), recordings=len(recs),
        murmur=Counter(pdf.Murmur), outcome=Counter(pdf.Outcome), campaign=Counter(pdf.Campaign),
        rec_label=Counter(recs.rec_label), locations=Counter(recs["loc"]),
        linked_groups=int((grp_folds.n > 1).sum()),
        linked_groups_split_across_folds=int(((grp_folds.n > 1) & ((grp_folds.folds > 1) | (grp_folds.splits > 1))).sum()),
        identical_audio_across_patients=len(dup),
        split_sizes={f"{s}/{f}": int(n) for (s, f), n in pdf.groupby(["split", "fold"]).size().items()},
        murmur_by_fold={str(f): dict(Counter(d.Murmur)) for f, d in pdf.groupby("fold")},
        duration_s_by_rec_label=recs.groupby("rec_label").dur.describe()[["mean", "50%", "min", "max"]].round(2).to_dict("index"),
        n_recs_by_murmur=recs.merge(pdf[["patient", "Murmur"]]).groupby("Murmur").patient.value_counts().groupby("Murmur").mean().round(2).to_dict(),
    )
    assert audit["linked_groups_split_across_folds"] == 0 and len(dup) == 0, audit
    recs.to_csv(DATA / "recordings.csv", index=False)
    pdf.to_csv(DATA / "patients.csv", index=False)
    splits = {p: (s, int(f)) for p, s, f in zip(pdf.patient, pdf.split, pdf.fold)}
    blob = json.dumps(splits, sort_keys=True)
    json.dump(dict(sha256=hashlib.sha256(blob.encode()).hexdigest()[:16], splits=splits), open(DATA / "splits.json", "w"))
    json.dump(audit, open(DATA / "audit.json", "w"), indent=1, default=str)
    print(json.dumps(audit, indent=1, default=str))


if __name__ == "__main__":
    main()
