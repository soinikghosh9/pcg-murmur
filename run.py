"""Resumable CV driver.  py run.py <exp> [--seeds 0 1 2 3 4] [--folds 0 1 2 3 4]
    py run.py <exp> --profile      short throughput / VRAM / GPU-utilisation pass
Finished units (pred.json present) are skipped, so a restart continues where it stopped."""
import argparse
import ctypes
import json
import subprocess
import threading
import time
import traceback

import numpy as np
import torch

from pcgm.data import Feats, load_tables, save_json
from pcgm.paths import RUNS

EXPS = {
    "cnn": dict(model="cnn", feat="mel", epochs=40, bs=64, lr=1e-3, wd=1e-2, save=True),
    "tcn": dict(model="tcn", feat="mel", epochs=40, bs=64, lr=1e-3, wd=1e-2, eval="full"),
    "fusion": dict(model="fusion", feat="mel", init="cnn", epochs=15, bs=16, lr=2e-4, head_lr=1e-3, wd=1e-2, eval_bs=64, eval_every=3),
    "ast": dict(model="ast", feat="ast", norm=False, epochs=12, bs=16, lr=2e-5, head_lr=1e-3, wd=1e-2, eval_bs=64, eval_every=2),
    "cnn_syn": dict(model="cnn", feat="mel", epochs=40, bs=64, lr=1e-3, wd=1e-2, synth_frac=0.25),
    "cnn_realmix": dict(model="cnn", feat="mel", epochs=40, bs=64, lr=1e-3, wd=1e-2, real_mix_frac=0.25),
}
STATUS = RUNS / "status.json"


def keep_awake():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def status(**kw):
    s = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
    s.update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    save_json(STATUS, s)
    lines = [f"# Run status ({s['updated']})", ""] + [f"- **{k}**: {v}" for k, v in s.items() if k != "updated"]
    (RUNS / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


VRAM_GB = {"cnn": 1.0, "tcn": 1.0, "fusion": 1.5, "cnn_syn": 1.0, "cnn_realmix": 1.0, "ast": 4.5, "ldm": 4.0}


def wait_for_vram(exp):
    """Another program on this GPU (seen: strata-poly.exe, up to 6.7 GB) makes Windows page an
    oversized job to host RAM at ~20x slower. Wait until the job's measured peak fits."""
    need = VRAM_GB.get(exp, 2.0) + 0.5
    while True:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().split(", ")
        free = (int(q[0]) - int(q[1])) / 1024
        if free >= need:
            return
        status(waiting=f"{exp}: needs {need:.1f} GB free VRAM, {free:.1f} GB free; another GPU process is using it")
        time.sleep(60)


def gpu_sampler(stop, out):
    while not stop.is_set():
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().split(", ")
        out.append((int(q[0]), int(q[1])))
        time.sleep(1)


def profile(exp, cfg, seconds=90):
    from pcgm.cv import Unit
    import psutil
    u = Unit(exp, cfg, 0, 0)
    torch.cuda.reset_peak_memory_stats()
    u.train(max_steps=10)                       # warm-up / cudnn autotune
    stop, util = threading.Event(), []
    th = threading.Thread(target=gpu_sampler, args=(stop, util), daemon=True)
    th.start()
    t0, steps = time.time(), 0
    while time.time() - t0 < seconds:
        model, info = u.train(max_steps=50)
        steps += info["steps"]
    torch.cuda.synchronize()
    dt = time.time() - t0
    stop.set()
    th.join()
    tt = time.time()
    u.val_loss(model)
    res = dict(exp=exp, bs=cfg["bs"], train_samples_per_s=round(steps * cfg["bs"] / dt, 1),
               val_pass_s=round(time.time() - tt, 1), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
               gpu_util_mean=round(float(np.mean([a for a, _ in util])), 1), gpu_mem_used_mb_max=max(b for _, b in util),
               cpu_percent=psutil.cpu_percent(1), ram_used_gb=round(psutil.virtual_memory().used / 2**30, 1))
    print(json.dumps(res))
    save_json(RUNS / "profile" / f"{exp}.json", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    cfg = EXPS[a.exp]
    keep_awake()
    if a.profile:
        return profile(a.exp, cfg)
    from pcgm.cv import Unit
    folds = [f if f == "tune" else int(f) for f in a.folds]
    tables = load_tables()
    feats = Feats(cfg.get("feat", "mel"), tables[1].rec)
    units = [(s, f) for s in a.seeds for f in folds]
    todo = [(s, f) for s, f in units if not (RUNS / a.exp / f"s{s}" / f"f{f}" / "pred.json").exists()]
    logf = open(RUNS / f"{a.exp}.log", "a", buffering=1)
    log = lambda m: (logf.write(time.strftime("%H:%M:%S ") + m + "\n"), print(m, flush=True))
    times = []
    for i, (s, f) in enumerate(todo):
        eta = f"{np.mean(times) * (len(todo) - i) / 60:.0f} min" if times else "?"
        status(stage=a.exp, progress=f"unit {i + 1}/{len(todo)} (seed {s}, fold {f}); {len(units) - len(todo)} done earlier",
               eta=eta, last_error=None)
        wait_for_vram(a.exp)
        status(waiting=None)
        t0 = time.time()
        try:
            u = Unit(a.exp, cfg, f, s, tables=tables, feats=feats)
            if cfg.get("synth_frac"):
                from pcgm.ldm import load_synth
                u.synth = load_synth(f, u.mu, u.sd)
            r = u.run(log)
            log(f"DONE {a.exp} s{s} f{f} val_wacc {r['val_wacc']:.3f} test_wacc {r['test_wacc_fast']:.3f} "
                f"best_ep {r.get('best_epoch')} {r['sec'] / 60:.1f} min")
        except Exception:
            err = traceback.format_exc()
            log(err)
            status(last_error=err[-800:])
            raise
        times.append(time.time() - t0)
        torch.cuda.empty_cache()
    status(stage=a.exp, progress=f"finished {len(units)} units", eta="0 min")


if __name__ == "__main__":
    main()
