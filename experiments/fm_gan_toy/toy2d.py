"""Stage 0: flow map + adversarial criteria on 2D toy data.

Question: which discriminator criterion improves few-step quality of a flow map
without hurting multi-step sampling?

Convention (same as AFM / CAFM / CAMF): z_t = (1 - t) x + t * eps, t = 0 data, t = 1 noise.
Flow map (MeanFlow style): average velocity u(z_t, r, t), jump  z_r = z_t - (t - r) u.

Phase A: train with the MeanFlow loss only (shared by all variants).
Phase B: continue from the same checkpoint with  MeanFlow loss + lambda * adversarial loss.

Variants (phase B):
  none      MeanFlow only (control: same extra steps, no discriminator)
  onestep   AYF-style: RpGAN on one-step samples u(z, 0, 1) vs data, D(x) at t = 0
  endpoint  AFM-style: RpGAN on jump endpoints D(z_r_hat, r) vs D(z_r', r), any interval
  velocity  CAFM-style: LS game on the JVP of a potential D along (v, 1); trains u(z, t, t) only
  interval  CAMF-style: LS game on (D(z_t, t) - D(z_r, r)) / (t - r), real vs predicted jump

Usage:
  python toy2d.py --variants none,onestep,endpoint,velocity,interval --seeds 0 --device cpu
  python toy2d.py --device cuda --seeds 0,1,2          # on Colab
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jvp

# ----------------------------------------------------------------------------- data


def sample_data(name, n, device, gen=None):
    if name == "8gauss":
        k = torch.randint(0, 8, (n,), device=device, generator=gen)
        ang = k.float() * (2 * math.pi / 8)
        centers = torch.stack([torch.cos(ang), torch.sin(ang)], 1) * 2.0
        return centers + 0.08 * torch.randn(n, 2, device=device, generator=gen)
    if name == "checker":
        x1 = torch.rand(n, device=device, generator=gen) * 4 - 2
        x2 = torch.rand(n, device=device, generator=gen) - torch.randint(0, 2, (n,), device=device, generator=gen).float() * 2
        x2 = x2 + (torch.floor(x1) % 2)
        return torch.stack([x1, x2], 1) * 1.0
    raise ValueError(name)


def mode_centers(name, device):
    if name != "8gauss":
        return None
    ang = torch.arange(8, device=device).float() * (2 * math.pi / 8)
    return torch.stack([torch.cos(ang), torch.sin(ang)], 1) * 2.0


# ----------------------------------------------------------------------------- networks


class TimeEmb(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(30.0), dim // 2)))

    def forward(self, t):
        a = t[:, None] * self.freq[None]
        return torch.cat([torch.sin(a), torch.cos(a)], 1)


class FlowMap(nn.Module):
    """u_theta(z, r, t): average velocity over [r, t]."""

    def __init__(self, hidden=256, depth=4):
        super().__init__()
        self.et, self.ed = TimeEmb(), TimeEmb()
        layers, d = [], 2 + 64
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, z, r, t):
        return self.net(torch.cat([z, self.et(t), self.ed(t - r)], 1))


class Disc(nn.Module):
    """Scalar D(x, t)."""

    def __init__(self, hidden=256, depth=3):
        super().__init__()
        self.et = TimeEmb()
        layers, d = [], 2 + 32
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, self.et(t)], 1)).squeeze(1)


# ----------------------------------------------------------------------------- losses


def sample_rt(n, device, frac_equal=0.25):
    a, b = torch.rand(n, device=device), torch.rand(n, device=device)
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    eq = torch.rand(n, device=device) < frac_equal
    r = torch.where(eq, t, r)
    return r, t


def meanflow_loss(G, x, eps):
    """MeanFlow identity  u = v - (t - r) du/dt  with stop-gradient target."""
    n = x.shape[0]
    r, t = sample_rt(n, x.device)
    z = (1 - t[:, None]) * x + t[:, None] * eps
    v = eps - x
    u, dudt = jvp(lambda z_, r_, t_: G(z_, r_, t_), (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
    target = (v - (t - r)[:, None] * dudt).detach()
    err = ((u - target) ** 2).sum(1)
    w = 1.0 / (err.detach() + 1e-3)          # MeanFlow adaptive weighting, p = 1
    return (w * err).mean(), err.mean()


def rp(a, b):
    """Relativistic pairing loss: push a above b."""
    return F.softplus(-(a - b)).mean()


def r1_penalty(D, x, t):
    x = x.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(D(x, t).sum(), x, create_graph=True)
    return (g ** 2).sum(1).mean()


def interval_pairs(n, device, min_gap=0.01):
    a, b = torch.rand(n, device=device), torch.rand(n, device=device)
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    t = torch.clamp(t, min=min_gap)
    r = torch.minimum(r, t - min_gap).clamp(min=0.0)
    return r, t


def adv_step(variant, G, D, optD, x, eps, args):
    """One discriminator update and the generator adversarial loss. Returns (loss_G, stats)."""
    n, dev = x.shape[0], x.device
    st = {}
    if variant == "onestep":
        one, zero = torch.ones(n, device=dev), torch.zeros(n, device=dev)
        fake = eps - G(eps, zero, one)
        for _ in range(args.n_d):
            lD = rp(D(x, zero), D(fake.detach(), zero))
            lD = lD + args.gp * (r1_penalty(D, x, zero) + r1_penalty(D, fake.detach(), zero))
            optD.zero_grad(); lD.backward(); optD.step()
        lG = rp(D(fake, zero), D(x, zero))
    elif variant == "endpoint":
        r, t = interval_pairs(n, dev)
        z_t = (1 - t[:, None]) * x + t[:, None] * eps
        x2, e2 = sample_data(args.data, n, dev), torch.randn(n, 2, device=dev)
        z_r_real = (1 - r[:, None]) * x2 + r[:, None] * e2       # independent sample at r (AFM)
        z_r_fake = z_t - (t - r)[:, None] * G(z_t, r, t)
        for _ in range(args.n_d):
            lD = rp(D(z_r_real, r), D(z_r_fake.detach(), r))
            lD = lD + args.gp * (r1_penalty(D, z_r_real, r) + r1_penalty(D, z_r_fake.detach(), r))
            optD.zero_grad(); lD.backward(); optD.step()
        lG = rp(D(z_r_fake, r), D(z_r_real, r))
    elif variant == "velocity":
        t = torch.rand(n, device=dev)
        z_t = (1 - t[:, None]) * x + t[:, None] * eps
        v = eps - x
        one = torch.ones_like(t)
        g = G(z_t, t, t)

        def djvp(tan):
            return jvp(lambda z_, t_: D(z_, t_), (z_t, t), (tan, one))

        for _ in range(args.n_d):
            d0, dv = djvp(v)
            _, dg = djvp(g.detach())
            lD = ((dv - 1) ** 2).mean() + ((dg + 1) ** 2).mean() + args.cp * (d0 ** 2).mean()
            optD.zero_grad(); lD.backward(); optD.step()
        _, dg = djvp(g)
        lG = ((dg - 1) ** 2).mean()
    elif variant == "interval":
        r, t = interval_pairs(n, dev)
        z_t = (1 - t[:, None]) * x + t[:, None] * eps
        z_r = (1 - r[:, None]) * x + r[:, None] * eps            # same conditional path (CAMF)
        z_r_hat = z_t - (t - r)[:, None] * G(z_t, r, t)
        dt = (t - r)
        for _ in range(args.n_d):
            dt_ = D(z_t, t)
            a_real = (dt_ - D(z_r, r)) / dt
            d_hat = D(z_r_hat.detach(), r)
            a_fake = (dt_ - d_hat) / dt
            lD = ((a_real - 1) ** 2).mean() + ((a_fake + 1) ** 2).mean()
            lD = lD + args.cp * (dt_ ** 2 + D(z_r, r) ** 2 + d_hat ** 2).mean()
            optD.zero_grad(); lD.backward(); optD.step()
        a_fake = (D(z_t, t) - D(z_r_hat, r)) / dt
        lG = ((a_fake - 1) ** 2).mean()
    else:
        raise ValueError(variant)
    st["lossD"] = float(lD)
    return lG, st


# ----------------------------------------------------------------------------- evaluation


@torch.no_grad()
def sample(G, n, nfe, device, gen=None):
    z = torch.randn(n, 2, device=device, generator=gen)
    ts = torch.linspace(1, 0, nfe + 1, device=device)
    for k in range(nfe):
        t = torch.full((n,), float(ts[k]), device=device)
        r = torch.full((n,), float(ts[k + 1]), device=device)
        z = z - (t - r)[:, None] * G(z, r, t)
    return z


def w2_exact(a, b):
    from scipy.optimize import linear_sum_assignment
    a, b = a.cpu().double().numpy(), b.cpu().double().numpy()
    c = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    i, j = linear_sum_assignment(c)
    return float(np.sqrt(c[i, j].mean()))


def mmd_rbf(a, b, scales=(0.05, 0.2, 1.0)):
    def k(x, y):
        d = torch.cdist(x, y) ** 2
        return sum(torch.exp(-d / (2 * s * s)) for s in scales)
    return float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())


def mode_stats(x, centers, radius=0.3):
    d = torch.cdist(x, centers)
    dmin, idx = d.min(1)
    good = dmin < radius
    counts = torch.bincount(idx[good], minlength=centers.shape[0]).float()
    covered = int((counts > 0.02 * len(x) / centers.shape[0]).sum())
    w = counts / counts.sum().clamp(min=1)
    tv = float(0.5 * (w - 1.0 / centers.shape[0]).abs().sum())
    return {"precision": float(good.float().mean()), "modes": covered, "mode_tv": tv}


def evaluate(G, args, device, n=2000, nfes=(1, 2, 4, 8)):
    gen = torch.Generator(device=device).manual_seed(1234)
    ref = sample_data(args.data, n, device, torch.Generator(device=device).manual_seed(999))
    out = {}
    centers = mode_centers(args.data, device)
    for k in nfes:
        s = sample(G, n, k, device, gen)
        m = {"w2": w2_exact(s, ref), "mmd": mmd_rbf(s, ref)}
        if centers is not None:
            m.update(mode_stats(s, centers))
        out[k] = m
    return out


def grad_vs_interval(variant, G, D, args, device, n=4096):
    """Mean norm of d(adv loss)/d(u) per interval-length bin: does the signal vanish as t - r -> 0?"""
    if variant not in ("endpoint", "interval"):
        return None
    x, eps = sample_data(args.data, n, device), torch.randn(n, 2, device=device)
    bins = [(0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.0)]
    res = {}
    for lo, hi in bins:
        t = torch.rand(n, device=device) * (1 - hi) + hi
        r = t - (torch.rand(n, device=device) * (hi - lo) + lo)
        r = r.clamp(min=0)
        z_t = (1 - t[:, None]) * x + t[:, None] * eps
        u = G(z_t, r, t).detach().requires_grad_(True)
        z_hat = z_t - (t - r)[:, None] * u
        if variant == "endpoint":
            x2, e2 = sample_data(args.data, n, device), torch.randn(n, 2, device=device)
            z_real = (1 - r[:, None]) * x2 + r[:, None] * e2
            l = rp(D(z_hat, r), D(z_real, r))
        else:
            l = (((D(z_t, t) - D(z_hat, r)) / (t - r) - 1) ** 2).mean()
        (g,) = torch.autograd.grad(l * n, u)
        res[f"{lo}-{hi}"] = float(g.norm(dim=1).mean())
    return res


# ----------------------------------------------------------------------------- main


def run(variant, seed, args, device, base_state):
    torch.manual_seed(seed)
    G = FlowMap().to(device)
    G.load_state_dict(base_state)
    D = Disc().to(device)
    optG = torch.optim.Adam(G.parameters(), lr=args.lr_b, betas=(0.0, 0.99))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.0, 0.99))
    ema = FlowMap().to(device); ema.load_state_dict(base_state)
    log = []
    t0 = time.time()
    for it in range(args.steps_b):
        x, eps = sample_data(args.data, args.batch, device), torch.randn(args.batch, 2, device=device)
        lmf, mse = meanflow_loss(G, x, eps)
        loss, st = lmf, {}
        if variant != "none":
            lG, st = adv_step(variant, G, D, optD, x, eps, args)
            if it >= args.d_warmup:                 # first train D alone, then couple
                loss = lmf + args.lam * lG
        optG.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); optG.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), G.parameters()):
                pe.lerp_(p, 1 - args.ema)
        if (it + 1) % args.log_every == 0:
            ev = evaluate(ema, args, device, n=1000, nfes=(1, 8))
            log.append({"it": it + 1, "mf_mse": float(mse), **st, "w2_1": ev[1]["w2"], "w2_8": ev[8]["w2"]})
            print(f"  [{variant} s{seed}] it {it+1} mf_mse {float(mse):.4f} w2@1 {ev[1]['w2']:.3f} w2@8 {ev[8]['w2']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    final = evaluate(ema, args, device)
    return ema, D, final, log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="8gauss", choices=["8gauss", "checker"])
    p.add_argument("--variants", default="none,onestep,endpoint,velocity,interval")
    p.add_argument("--seeds", default="0")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--steps_a", type=int, default=6000, help="phase A: MeanFlow pretraining")
    p.add_argument("--steps_b", type=int, default=3000, help="phase B: + adversarial")
    p.add_argument("--lr_a", type=float, default=1e-3)
    p.add_argument("--lr_b", type=float, default=1e-4)
    p.add_argument("--lr_d", type=float, default=4e-4)
    p.add_argument("--lam", type=float, default=0.5, help="adversarial weight")
    p.add_argument("--n_d", type=int, default=4, help="D updates per G update")
    p.add_argument("--d_warmup", type=int, default=500, help="phase-B steps where only D is trained")
    p.add_argument("--gp", type=float, default=0.1, help="R1/R2 weight (RpGAN variants)")
    p.add_argument("--cp", type=float, default=1e-3, help="centering penalty (LS variants)")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    variants = args.variants.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    results = {"args": vars(args), "runs": {}}

    for seed in seeds:
        # ---- phase A (shared)
        torch.manual_seed(seed)
        G = FlowMap().to(device)
        opt = torch.optim.Adam(G.parameters(), lr=args.lr_a)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps_a)
        t0 = time.time()
        for it in range(args.steps_a):
            x, eps = sample_data(args.data, args.batch, device), torch.randn(args.batch, 2, device=device)
            loss, mse = meanflow_loss(G, x, eps)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); opt.step(); sched.step()
            if (it + 1) % 2000 == 0:
                print(f"[phase A s{seed}] it {it+1} mse {float(mse):.4f} ({time.time()-t0:.0f}s)", flush=True)
        base = {k: v.detach().clone() for k, v in G.state_dict().items()}
        results["runs"].setdefault("base", {})[seed] = evaluate(G, args, device)
        print(f"[base s{seed}]", json.dumps({k: round(v['w2'], 4) for k, v in results['runs']['base'][seed].items()}))

        # ---- phase B (per variant, same start)
        for var in variants:
            ema, D, final, log = run(var, seed, args, device, base)
            entry = {"final": final, "log": log, "grad_vs_interval": grad_vs_interval(var, ema, D, args, device)}
            results["runs"].setdefault(var, {})[seed] = entry
            torch.save(ema.state_dict(), os.path.join(args.out, f"G_{var}_s{seed}.pt"))
            print(f"[{var} s{seed}] final", json.dumps({k: round(v["w2"], 4) for k, v in final.items()}), flush=True)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(results, f, indent=1)
    print("saved", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()
