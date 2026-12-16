"""Official PhysioNet 2022 scorer wrapper, plus a fast weighted accuracy used only for
threshold search and bootstrap.  `official()` asserts the two agree on every call."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from .paths import MURMUR, SCORER, raw_dir

sys.path.insert(0, str(SCORER))
from evaluate_model import evaluate_model  # noqa: E402
from helper_code import save_challenge_outputs  # noqa: E402

W = np.array([5.0, 3.0, 1.0])  # Present, Unknown, Absent (evaluate_model.compute_weighted_accuracy)
CLS = {c: i for i, c in enumerate(MURMUR)}


def weighted_acc(y, yhat):
    """y, yhat: int arrays of class indices in MURMUR order."""
    w = W[y]
    return float((w * (y == yhat)).sum() / w.sum())


def decide(p, tp, tu):
    """p: (n,3) patient probabilities [P,U,A]. Present if p_P>tp, else Unknown if p_U>tu, else Absent."""
    return np.where(p[:, 0] > tp, 0, np.where(p[:, 1] > tu, 1, 2))


GRID = np.round(np.arange(0.02, 0.99, 0.02), 2)


def fit_thresholds(p, y):
    S = np.array([[weighted_acc(y, decide(p, tp, tu)) for tu in GRID] for tp in GRID])
    ties = np.argwhere(S >= S.max() - 1e-12)
    c = ties.mean(0)                               # centre of the tied plateau, not its corner
    i, j = ties[np.argmin(((ties - c) ** 2).sum(1))]
    return float(GRID[i]), float(GRID[j])


def official(pids, yhat, prob):
    """Run the unmodified evaluate_model.py on per-patient outputs. Returns dict of murmur scores."""
    src = raw_dir() / "training_data"
    with tempfile.TemporaryDirectory() as d:
        lab, out = Path(d) / "labels", Path(d) / "outputs"
        lab.mkdir(), out.mkdir()
        for pid, k, pr in zip(pids, yhat, prob):
            shutil.copy(src / f"{pid}.txt", lab / f"{pid}.txt")
            onehot = [int(i == k) for i in range(3)]
            save_challenge_outputs(out / f"{pid}.csv", pid, MURMUR + ["Abnormal", "Normal"],
                                   onehot + [1, 0], list(np.round(pr, 6)) + [0.5, 0.5])
        m, _ = evaluate_model(str(lab), str(out))
    res = dict(weighted_accuracy=m[9], auroc=m[1], auprc=m[2], f_measure=m[5], accuracy=m[7],
               accuracy_classes=dict(zip(m[0], map(float, m[8]))))
    return res


def check_official(pids, y, yhat, prob):
    res = official(pids, yhat, prob)
    fast = weighted_acc(np.asarray(y), np.asarray(yhat))
    assert abs(res["weighted_accuracy"] - fast) < 1e-9, (res["weighted_accuracy"], fast)
    return res
