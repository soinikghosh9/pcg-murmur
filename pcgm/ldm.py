"""Stage 4: latent diffusion generator for 4-s log-mel PCG crops, conditioned on murmur class/grade.
Design carried over from GenEEG: VAE (4x down) + latent UNet, v-prediction with a cosine schedule,
classifier-free guidance (label dropout), DDIM sampling.  One generator per outer fold, trained only
on that fold's training patients, so no test patient reaches the synthetic data.
    py -m pcgm.ldm --fold 0        (resumable: vae.pt, ldm.pt, synth.npz per fold)"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CROP, Feats, load_tables, save_json, unit_split
from .paths import RUNS

DEV = "cuda"
# conditioning classes for a crop: 0 Absent, 1 Unknown, 2/3/4 Present with systolic grade I/II/III (/VI); 5 = null
GRADE = {"I/VI": 2, "II/VI": 3, "III/VI": 4}
N_COND = 6
SYN_DIR = RUNS / "synth"


def crop_classes(P, R):
    g = P.set_index("patient")["Systolic murmur grading"]
    c = np.where(R.y == 2, 0, np.where(R.y == 1, 1, 0))
    pres = (R.y == 0).values
    c[pres] = [GRADE.get(str(g[p]), 3) for p in R.patient[pres]]   # ungraded (diastolic-only) Present -> II
    return c


# ---------------- VAE ----------------
class Res(nn.Module):
    def __init__(self, i, o, temb=0):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, padding=1)
        self.t = nn.Linear(temb, o) if temb else None
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, t=None):
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None:
            h = h + self.t(t)[:, :, None, None]
        return self.skip(x) + self.c2(F.silu(self.n2(h)))


class VAE(nn.Module):
    def __init__(self, z=4, ch=(32, 64, 128)):
        super().__init__()
        self.e_in = nn.Conv2d(1, ch[0], 3, padding=1)
        self.e = nn.Sequential(Res(ch[0], ch[0]), nn.Conv2d(ch[0], ch[1], 3, 2, 1), Res(ch[1], ch[1]),
                               nn.Conv2d(ch[1], ch[2], 3, 2, 1), Res(ch[2], ch[2]), nn.GroupNorm(8, ch[2]), nn.SiLU(),
                               nn.Conv2d(ch[2], 2 * z, 1))
        self.d = nn.Sequential(nn.Conv2d(z, ch[2], 3, padding=1), Res(ch[2], ch[2]), nn.Upsample(scale_factor=2),
                               nn.Conv2d(ch[2], ch[1], 3, padding=1), Res(ch[1], ch[1]), nn.Upsample(scale_factor=2),
                               nn.Conv2d(ch[1], ch[0], 3, padding=1), Res(ch[0], ch[0]), nn.GroupNorm(8, ch[0]), nn.SiLU(),
                               nn.Conv2d(ch[0], 1, 3, padding=1))

    def encode(self, x):
        mu, lv = self.e(self.e_in(x[:, None])).chunk(2, 1)
        return mu, lv.clamp(-20, 10)

    def decode(self, z):
        return self.d(z)[:, 0]


# ---------------- latent UNet ----------------
def t_embed(t, d):
    f = torch.exp(-math.log(10000) * torch.arange(d // 2, device=t.device) / (d // 2))
    a = t[:, None].float() * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n, self.a = nn.GroupNorm(8, c), nn.MultiheadAttention(c, 4, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.n(x).flatten(2).transpose(1, 2)
        return x + self.a(h, h, h, need_weights=False)[0].transpose(1, 2).view(B, C, H, W)


class UNet(nn.Module):
    def __init__(self, z=4, ch=(64, 128, 256), temb=256):
        super().__init__()
        self.temb = temb
        self.tmlp = nn.Sequential(nn.Linear(temb, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.cemb = nn.Embedding(N_COND, temb)
        self.inp = nn.Conv2d(z, ch[0], 3, padding=1)
        self.d0, self.d1 = Res(ch[0], ch[0], temb), Res(ch[1], ch[1], temb)
        self.down0, self.down1 = nn.Conv2d(ch[0], ch[1], 3, 2, 1), nn.Conv2d(ch[1], ch[2], 3, 2, 1)
        self.mid1, self.mid_a, self.mid2 = Res(ch[2], ch[2], temb), Attn(ch[2]), Res(ch[2], ch[2], temb)
        self.up1 = nn.ConvTranspose2d(ch[2], ch[1], 4, 2, 1)
        self.u1 = Res(2 * ch[1], ch[1], temb)
        self.up0 = nn.ConvTranspose2d(ch[1], ch[0], 4, 2, 1)
        self.u0 = Res(2 * ch[0], ch[0], temb)
        self.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], z, 3, padding=1))

    def forward(self, x, t, c):
        e = self.tmlp(t_embed(t, self.temb)) + self.cemb(c)
        h0 = self.d0(self.inp(x), e)
        h1 = self.d1(self.down0(h0), e)
        m = self.mid2(self.mid_a(self.mid1(self.down1(h1), e)), e)
        u1 = self.u1(torch.cat([self.up1(m), h1], 1), e)
        return self.out(self.u0(torch.cat([self.up0(u1), h0], 1), e))


def alpha_sigma(t):                      # cosine schedule, t in [0,1]
    a = torch.cos((t + 0.008) / 1.008 * math.pi / 2)
    return a, torch.sqrt(1 - a ** 2)


@torch.no_grad()
def ddim(unet, c, shape, steps=50, w=2.0, gen=None):
    x = torch.randn(shape, device=DEV, generator=gen)
    ts = torch.linspace(0.999, 0.0, steps + 1, device=DEV)
    null = torch.full_like(c, N_COND - 1)
    for i in range(steps):
        t = ts[i].expand(shape[0])
        a, s = [v.view(-1, 1, 1, 1) for v in alpha_sigma(t)]
        with torch.autocast(DEV, torch.bfloat16):
            v = unet(torch.cat([x, x]), torch.cat([t, t]), torch.cat([c, null])).float()
        vc, vu = v.chunk(2)
        v = vu + w * (vc - vu)
        x0, eps = a * x - s * v, s * x + a * v
        a2, s2 = [u.view(-1, 1, 1, 1) for u in alpha_sigma(ts[i + 1].expand(shape[0]))]
        x = a2 * x0 + s2 * eps
    return x


# ---------------- per-fold pipeline ----------------
def fold_data(fold):
    P, R = load_tables()
    train, _, _ = unit_split(P, fold, 0)          # outer-train minus inner validation (fold-only split)
    Rt = R[R.patient.isin(train)].reset_index(drop=True)
    feats = Feats("mel", Rt.rec)
    mu, sd = feats.norm_stats(Rt.rec)
    return P, Rt, feats, mu, sd, crop_classes(P, Rt)


def batch(feats, recs, cls, p, mu, sd, rng, bs):
    idx = rng.choice(len(recs), bs, p=p)
    X = np.stack([feats.crop(recs[i], rng)[0] for i in idx])
    X = np.nan_to_num((X - mu) / sd, nan=0.0)
    return torch.from_numpy(X).to(DEV, non_blocking=True), torch.from_numpy(cls[idx]).to(DEV)


def train_fold(fold, vae_steps=6000, ldm_steps=30000, bs=64, n_present=3000, n_unknown=1500, log=print):
    out = SYN_DIR / f"f{fold}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "synth.npz").exists():
        return
    torch.manual_seed(fold)
    rng = np.random.default_rng(fold)
    P, Rt, feats, mu, sd, cls = fold_data(fold)
    recs = list(Rt.rec)
    cnt = np.bincount(cls, minlength=N_COND).astype(float)
    p = 1 / np.sqrt(cnt[cls])                  # mild rebalancing so minority classes are learned
    p /= p.sum()
    info = dict(fold=fold, crop_class_counts=cnt.tolist())

    vae = VAE().to(DEV)
    if (out / "vae.pt").exists():
        vae.load_state_dict(torch.load(out / "vae.pt"))
    else:
        opt = torch.optim.AdamW(vae.parameters(), 2e-4)
        t0 = time.time()
        for st in range(vae_steps):
            x, _ = batch(feats, recs, cls, p, mu, sd, rng, bs)
            with torch.autocast(DEV, torch.bfloat16):
                m, lv = vae.encode(x)
                z = m + torch.randn_like(m) * (0.5 * lv).exp()
                xr = vae.decode(z).float()
            rec = F.l1_loss(xr, x)
            kl = 0.5 * (m.float() ** 2 + lv.float().exp() - 1 - lv.float()).mean()
            loss = rec + 1e-3 * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if st % 1000 == 0 or st == vae_steps - 1:
                log(f"vae f{fold} {st}/{vae_steps} l1 {rec.item():.3f} kl {kl.item():.3f} {(st + 1) * bs / (time.time() - t0):.0f} crops/s")
        torch.save(vae.state_dict(), out / "vae.pt")
    vae.eval()
    with torch.no_grad():
        zs = torch.cat([vae.encode(batch(feats, recs, cls, p, mu, sd, rng, bs)[0])[0] for _ in range(20)])
        scale = float(1 / zs.std())
        xv, _ = batch(feats, recs, cls, p, mu, sd, rng, bs)
        info["vae_l1_on_train_batch"] = float(F.l1_loss(vae.decode(vae.encode(xv)[0]), xv))
    info["latent_scale"] = scale

    unet = UNet().to(DEV)
    if (out / "ldm.pt").exists():
        unet.load_state_dict(torch.load(out / "ldm.pt"))
    else:
        opt = torch.optim.AdamW(unet.parameters(), 2e-4, weight_decay=1e-2)
        ema = [q.detach().clone() for q in unet.parameters()]
        t0 = time.time()
        for st in range(ldm_steps):
            x, c = batch(feats, recs, cls, p, mu, sd, rng, bs)
            with torch.no_grad():
                z0 = vae.encode(x)[0] * scale
            c = torch.where(torch.rand(len(c), device=DEV) < 0.15, torch.full_like(c, N_COND - 1), c)
            t = torch.rand(len(c), device=DEV) * 0.999
            a, s = [v.view(-1, 1, 1, 1) for v in alpha_sigma(t)]
            eps = torch.randn_like(z0)
            zt = a * z0 + s * eps
            with torch.autocast(DEV, torch.bfloat16):
                v_hat = unet(zt, t, c).float()
            loss = F.mse_loss(v_hat, a * eps - s * z0)        # v-prediction target
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for e_, q in zip(ema, unet.parameters()):
                    e_.lerp_(q, 1e-3)
            if st % 2000 == 0 or st == ldm_steps - 1:
                log(f"ldm f{fold} {st}/{ldm_steps} loss {loss.item():.4f} {(st + 1) * bs / (time.time() - t0):.0f} crops/s")
        with torch.no_grad():
            for e_, q in zip(ema, unet.parameters()):
                q.copy_(e_)
        torch.save(unet.state_dict(), out / "ldm.pt")
    unet.eval()

    # generate: Present split across grades in proportion to the real training crops, plus Unknown
    pres_share = cnt[2:5] / cnt[2:5].sum()
    want = [(1, n_unknown)] + [(k, int(round(n_present * pres_share[k - 2]))) for k in (2, 3, 4)]
    gen = torch.Generator(DEV).manual_seed(1000 + fold)
    Xs, ys = [], []
    for k, n in want:
        for s0 in range(0, n, 100):
            m = min(100, n - s0)
            c = torch.full((m,), k, device=DEV, dtype=torch.long)
            z = ddim(unet, c, (m, 4, 16, CROP // 4), gen=gen) / scale
            with torch.no_grad():
                x = vae.decode(z).float().cpu().numpy()
            Xs.append((x * sd + mu).astype(np.float16))             # back to raw log-mel
            ys.append(np.full(m, 1 if k == 1 else 0))
    np.savez(out / "synth.npz", X=np.concatenate(Xs), y=np.concatenate(ys).astype(np.int64),
             cond=np.concatenate([np.full(n, k) for k, n in want]))
    info["generated"] = {str(k): n for k, n in want}
    save_json(out / "info.json", info)


def load_synth(fold, mu, sd):
    d = np.load(SYN_DIR / f"f{fold}" / "synth.npz")
    X = ((d["X"].astype(np.float32) - mu) / sd).astype(np.float32)
    return X, d["y"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--vae_steps", type=int, default=6000)
    ap.add_argument("--ldm_steps", type=int, default=30000)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    from run import keep_awake, status, wait_for_vram
    keep_awake()
    for i, f in enumerate(a.fold):
        wait_for_vram("ldm")
        status(stage="ldm", progress=f"generator for fold {f} ({i + 1}/{len(a.fold)})", eta="~45 min per fold (estimate)", last_error=None)
        train_fold(f, a.vae_steps, a.ldm_steps)
