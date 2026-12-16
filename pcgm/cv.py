"""One resumable CV unit = (experiment, fold, seed): train, early-stop and fit decision thresholds on
the inner validation split, predict the held-out fold. Writes runs/<exp>/s<seed>/f<fold>/pred.json."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import CROP, Feats, load_tables, save_json, to_patient, unit_split
from .models import ASTClassifier, CausalTCN, CNN, SiteFusion, n_params
from .paths import RUNS
from .score import decide, fit_thresholds, weighted_acc

DEV = "cuda"
torch.backends.cudnn.benchmark = True


def specaug(x, fmax=8, tmax=40):
    B, Fq, T = x.shape
    fr = torch.arange(Fq, device=x.device).view(1, Fq, 1)
    tr = torch.arange(T, device=x.device).view(1, 1, T)
    for _ in range(2):
        f0 = torch.randint(0, Fq - fmax, (B, 1, 1), device=x.device)
        fw = torch.randint(0, fmax + 1, (B, 1, 1), device=x.device)
        t0 = torch.randint(0, T - tmax, (B, 1, 1), device=x.device)
        tw = torch.randint(0, tmax + 1, (B, 1, 1), device=x.device)
        x = x.masked_fill(((fr >= f0) & (fr < f0 + fw)) | ((tr >= t0) & (tr < t0 + tw)), 0.0)
    return x + 0.2 * torch.randn(B, 1, 1, device=x.device)


def build(cfg):
    m = cfg["model"]
    if m == "cnn":
        return CNN()
    if m == "tcn":
        return CausalTCN()
    if m == "ast":
        return ASTClassifier(CROP)
    if m == "fusion":
        return SiteFusion(CNN())
    raise ValueError(m)


class Unit:
    def __init__(self, exp, cfg, fold, seed, tables=None, feats=None):
        self.exp, self.cfg, self.fold, self.seed = exp, cfg, fold, seed
        # fusion encodes a different number of crops every step; autotuning each shape costs more than it saves
        torch.backends.cudnn.benchmark = cfg["model"] != "fusion"
        self.P, self.R = tables or load_tables()
        self.tr, self.va, self.te = unit_split(self.P, fold, seed)
        self.out = RUNS / exp / f"s{seed}" / f"f{fold}"
        self.feats = feats or Feats(cfg.get("feat", "mel"), self.R.rec)
        Rtr = self.R[self.R.patient.isin(self.tr)]
        if cfg.get("norm", True):
            self.mu, self.sd = self.feats.norm_stats(Rtr.rec)
        else:
            n = next(iter(self.feats.x.values())).shape[0]
            self.mu, self.sd = np.zeros((n, 1), np.float32), np.ones((n, 1), np.float32)
        self.rng = np.random.default_rng(10_000 + 100 * (fold if fold != "tune" else 9) + seed)
        torch.manual_seed(seed)
        self.synth = None   # optional (X_norm, y) synthetic crops, set by the stage-4 runner

    # ---------- batching ----------
    def _norm(self, X):
        X = (X - self.mu) / self.sd
        return torch.from_numpy(np.nan_to_num(X, nan=0.0)).to(DEV)

    def rec_batch(self, recs, y, p, bs):
        idx = self.rng.choice(len(recs), bs, p=p)
        X = np.stack([self.feats.crop(recs[i], self.rng)[0] for i in idx])
        Xt, yt = self._norm(X), torch.from_numpy(y[idx]).to(DEV)
        if self.synth is not None and self.cfg.get("synth_frac", 0) > 0:
            k = int(bs * self.cfg["synth_frac"])
            j = self.rng.integers(0, len(self.synth[1]), k)
            Xt[:k] = torch.from_numpy(self.synth[0][j]).to(DEV)
            yt[:k] = torch.from_numpy(self.synth[1][j]).to(DEV)
        if self.cfg.get("real_mix_frac", 0) > 0:      # control arm for stage 4: same class mix, real crops
            k = int(bs * self.cfg["real_mix_frac"])
            if not hasattr(self, "_minority"):
                self._minority = [np.flatnonzero(y == 0), np.flatnonzero(y == 1)]
            cls = (self.rng.random(k) < 1 / 3).astype(int)   # 2:1 Present:Unknown, as in the synthetic set
            j = [self.rng.choice(self._minority[c]) for c in cls]
            Xt[:k] = self._norm(np.stack([self.feats.crop(recs[i], self.rng)[0] for i in j]))
            yt[:k] = torch.from_numpy(y[j]).to(DEV)
        return Xt, yt

    # ---------- inference ----------
    @torch.no_grad()
    def predict_recs(self, model, recs):
        model.eval()
        if self.cfg.get("eval") == "full":       # streaming model: one causal pass over the whole recording
            out = []
            for r in recs:
                x = self._norm(self.feats.x[r][None])
                T = x.shape[2]
                x = F.pad(x, (0, -T % 500))          # causal: right padding cannot change frames < T
                with torch.autocast(DEV, torch.bfloat16):
                    out.append(model.frames(x)[:, :, :T].float().mean(2).softmax(1).cpu().numpy()[0])
            return np.stack(out)
        wins, owner = [], []
        for i, r in enumerate(recs):
            w = self.feats.windows(r)
            wins += w
            owner += [i] * len(w)
        owner = np.array(owner)
        bs = self.cfg.get("eval_bs", 128)
        probs = []
        for s in range(0, len(wins), bs):
            with torch.autocast(DEV, torch.bfloat16):
                probs.append(model(self._norm(np.stack(wins[s:s + bs]))).float().softmax(1).cpu())
        probs = torch.cat(probs).numpy()
        return np.stack([probs[owner == i].mean(0) for i in range(len(recs))])

    @torch.no_grad()
    def predict_patients_fusion(self, model, pids):
        """Batched: mean window embedding per recording, then attention pooling per patient."""
        model.eval()
        Rs = self.R[self.R.patient.isin(pids)]
        wins, owner = [], []
        for i, r in enumerate(Rs.rec):
            w = self.feats.windows(r)
            wins += w
            owner += [i] * len(w)
        owner = torch.tensor(owner, device=DEV)
        bs = self.cfg.get("eval_bs", 128)
        embs = []
        for s in range(0, len(wins), bs):
            with torch.autocast(DEV, torch.bfloat16):
                embs.append(model.enc.embed(self._norm(np.stack(wins[s:s + bs]))).float())
        embs = torch.cat(embs)
        rec_e = torch.zeros(len(Rs), embs.shape[1], device=DEV).index_add_(0, owner, embs)
        rec_e /= torch.bincount(owner, minlength=len(Rs)).clamp(min=1)[:, None]
        rows = {p: np.flatnonzero(Rs.patient.values == p) for p in pids}
        R_max = max(len(v) for v in rows.values())
        E = torch.zeros(len(pids), R_max, rec_e.shape[1], device=DEV)
        loc = torch.zeros(len(pids), R_max, dtype=torch.long, device=DEV)
        mask = torch.zeros(len(pids), R_max, dtype=torch.bool, device=DEV)
        locs = torch.from_numpy(Rs.loc_id.values).to(DEV)
        for b, p in enumerate(pids):
            ix = torch.from_numpy(rows[p]).to(DEV)
            E[b, :len(ix)], loc[b, :len(ix)], mask[b, :len(ix)] = rec_e[ix], locs[ix], True
        logits, _ = model.pool(E, loc, mask)
        return logits.softmax(1).cpu().numpy()

    def patient_probs(self, model, pids):
        if self.cfg["model"] == "fusion":
            return pids, self.predict_patients_fusion(model, pids)
        Rs = self.R[self.R.patient.isin(pids)]
        got, p = to_patient(Rs, self.predict_recs(model, list(Rs.rec)))
        return got, p

    def val_loss(self, model):
        """Class-balanced NLL at the level the model is trained on (recording or patient)."""
        if self.cfg["model"] == "fusion":
            p = self.predict_patients_fusion(model, self.va)
            y = self.P.set_index("patient").loc[self.va, "y"].values
        else:
            Rv = self.R[self.R.patient.isin(self.va)]
            p, y = self.predict_recs(model, list(Rv.rec)), Rv.y.values
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1))
        return float(np.mean([nll[y == c].mean() for c in np.unique(y)]))

    # ---------- training ----------
    def train(self, log=print, max_steps=None):
        cfg = self.cfg
        model = build(cfg).to(DEV)
        if cfg["model"] == "fusion" and cfg.get("init"):
            sd = torch.load(RUNS / cfg["init"] / f"s{self.seed}" / f"f{self.fold}" / "model.pt", map_location=DEV)
            model.enc.load_state_dict(sd)
        enc_params = [p for n, p in model.named_parameters() if not n.startswith(("head", "proj", "loc", "att"))]
        head_params = [p for n, p in model.named_parameters() if n.startswith(("head", "proj", "loc", "att"))]
        opt = torch.optim.AdamW([{"params": enc_params, "lr": cfg["lr"]},
                                 {"params": head_params, "lr": cfg.get("head_lr", cfg["lr"])}], weight_decay=cfg.get("wd", 1e-2))
        bs, epochs = cfg["bs"], cfg["epochs"]
        if cfg["model"] == "fusion":
            Pt = self.P.set_index("patient").loc[self.tr]
            items, y = list(Pt.index), Pt.y.values
        else:
            Rt = self.R[self.R.patient.isin(self.tr)]
            items, y = list(Rt.rec), Rt.y.values
        cnt = np.bincount(y, minlength=3).astype(float)
        p = (1.0 / cnt[y]) / (1.0 / cnt[y]).sum()          # class-balanced sampling
        steps_ep = max(1, len(items) // bs)
        total = steps_ep * epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=total, pct_start=0.1)
        best, best_state, best_ep, hist = np.inf, None, -1, []
        step, t0 = 0, time.time()
        for ep in range(epochs):
            model.train()
            te = time.time()
            for _ in range(steps_ep):
                if cfg["model"] == "fusion":
                    x, loc, mask, yt = self.patient_batch(items, y, p, bs)
                    with torch.autocast(DEV, torch.bfloat16):
                        loss = F.cross_entropy(model(specaug(x.flatten(0, 1)).view_as(x), loc, mask).float(), yt)
                else:
                    x, yt = self.rec_batch(items, y, p, bs)
                    with torch.autocast(DEV, torch.bfloat16):
                        loss = F.cross_entropy(model(specaug(x)).float(), yt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                step += 1
                if max_steps and step >= max_steps:
                    return model, dict(steps=step, sec=time.time() - t0)
            if (ep + 1) % cfg.get("eval_every", 2) == 0 or ep == epochs - 1:
                vl = self.val_loss(model)
                hist.append((ep + 1, vl))
                if vl < best:
                    best, best_ep = vl, ep + 1
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                log(f"{self.exp} s{self.seed} f{self.fold} ep{ep + 1}/{epochs} loss {loss.item():.3f} "
                    f"val {vl:.3f} best@{best_ep} {steps_ep * bs / (time.time() - te):.0f} samples/s")
        model.load_state_dict(best_state)
        return model, dict(best_epoch=best_ep, best_val_loss=best, hist=hist, sec=time.time() - t0)

    def patient_batch(self, pids, y, p, bs, R_max=6):
        idx = self.rng.choice(len(pids), bs, p=p)
        Fq = self.mu.shape[0]
        X = np.full((bs, R_max, Fq, CROP), np.nan, np.float32)
        loc = np.zeros((bs, R_max), np.int64)
        mask = np.zeros((bs, R_max), bool)
        for b, i in enumerate(idx):
            if not hasattr(self, "_rows"):
                self._rows = {p: d for p, d in self.R.groupby("patient")}
            rr = self._rows[pids[i]]
            if len(rr) > R_max:
                rr = rr.iloc[self.rng.choice(len(rr), R_max, replace=False)]
            for j, (r, l) in enumerate(zip(rr.rec, rr.loc_id)):
                X[b, j] = self.feats.crop(r, self.rng)[0]
                loc[b, j], mask[b, j] = l, True
        Xt = self._norm(X)
        return Xt, torch.from_numpy(loc).to(DEV), torch.from_numpy(mask).to(DEV), torch.from_numpy(y[idx]).to(DEV)

    def run(self, log=print):
        model, info = self.train(log)
        vp, vprob = self.patient_probs(model, self.va)
        yv = self.P.set_index("patient").loc[vp, "y"].values
        tp, tu = fit_thresholds(vprob, yv)
        tpids, tprob = self.patient_probs(model, self.te)
        yhat = decide(tprob, tp, tu)
        yt = self.P.set_index("patient").loc[tpids, "y"].values
        res = dict(exp=self.exp, fold=self.fold, seed=self.seed, cfg=self.cfg, params=n_params(model),
                   thresholds=[tp, tu], val_wacc=weighted_acc(yv, decide(vprob, tp, tu)),
                   test_wacc_fast=weighted_acc(yt, yhat), pids=tpids, prob=tprob.round(6).tolist(),
                   yhat=yhat.tolist(), **info)
        if self.cfg.get("save", False):
            self.out.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.out / "model.pt")
        save_json(self.out / "pred.json", res)
        return res
