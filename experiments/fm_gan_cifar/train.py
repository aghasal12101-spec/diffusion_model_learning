"""CIFAR-10 flow map x GAN, stage 1.

Phase A:  train a MeanFlow-style flow map u(z, r, t) from scratch.
Phase B:  start from the phase-A EMA weights and continue with
          MeanFlow loss + lam * adversarial loss, one run per criterion:
            none      no discriminator (control: same extra steps)
            onestep   RpGAN on one-step samples vs data            (AYF-style)
            endpoint  RpGAN on jump endpoints D(z_r_hat, r)       (AFM-style)
            velocity  LS game on the JVP of D along (v, 1)        (CAFM-style)
            interval  LS game on (D(z_t,t) - D(z_r,r)) / (t - r)  (CAMF-style)

Convention: z_t = (1 - t) x + t eps (t = 0 data, t = 1 noise); jump z_r = z_t - (t - r) u(z_t, r, t).

Every run writes  <out>/ckpt.pt  (resumable),  <out>/log.jsonl  and  <out>/config.json.
Use --max_hours to stop cleanly before a Colab session ends; rerunning the same command resumes.

Examples
  python train.py --phase A --out /content/drive/MyDrive/fmgan/A --max_hours 10
  python train.py --phase B --variant interval --init /content/drive/MyDrive/fmgan/A/ckpt.pt \
                  --out /content/drive/MyDrive/fmgan/B_interval --steps 20000
  python train.py --phase A --benchmark 30          # print steps/s and exit
  python train.py --tiny --device cpu ...            # smoke test
"""
import argparse
import json
import math
import os
import subprocess
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.func import jvp

from models import CFMFlowMap, CFMVelocity, FlowMapUNet, TimeDisc, count_params, load_cfm_unet


# ----------------------------------------------------------------------------- utils


def bc(t):
    return t[:, None, None, None]


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(__file__) or ".",
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def data_iter(args, device):
    if args.fake_data:
        while True:
            yield torch.rand(args.batch, 3, 32, 32, device=device) * 2 - 1
    import torchvision
    import torchvision.transforms as T
    ds = torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True,
                                      transform=T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(0.5, 0.5)]))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                                     num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    while True:
        for x, _ in dl:
            yield x.to(device, non_blocking=True)


def build(args, device):
    """Returns (flow map G, discriminator D, frozen teacher velocity or None)."""
    teacher = None
    if args.tiny:
        G = FlowMapUNet(ch=32, mult=(1, 2), nres=1, attn_res=())
        D = TimeDisc(ch=16)
    elif args.arch == "cfm":
        G = CFMFlowMap(load_cfm_unet(args.cfm_ckpt))
        D = TimeDisc(ch=args.d_ch)
        teacher = CFMVelocity(load_cfm_unet(args.cfm_ckpt)).to(device).eval().requires_grad_(False)
    else:
        G = FlowMapUNet(ch=args.ch, mult=(1, 2, 2), nres=2, attn_res=(8,), dropout=args.dropout)
        D = TimeDisc(ch=args.d_ch)
    return G.to(device), D.to(device), teacher


# ----------------------------------------------------------------------------- MeanFlow


def logit_normal(n, device, mu, sigma):
    return torch.sigmoid(torch.randn(n, device=device) * sigma + mu)


def sample_rt(n, device, args):
    a, b = logit_normal(n, device, args.mu, args.sigma), logit_normal(n, device, args.mu, args.sigma)
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    r = torch.where(torch.rand(n, device=device) < args.frac_equal, t, r)
    return r, t


def meanflow_loss(G, x, eps, args, teacher=None):
    """MeanFlow identity u = v - (t - r) du/dt.  With a teacher, v is the teacher's (marginal) velocity
    at z_t, i.e. Eulerian flow map distillation (as AYF-EMD); otherwise the conditional velocity eps - x."""
    n = x.shape[0]
    r, t = sample_rt(n, x.device, args)
    z = (1 - bc(t)) * x + bc(t) * eps
    if teacher is not None and args.target == "teacher":
        with torch.no_grad():
            v = teacher(z, t).to(z.dtype)
    else:
        v = eps - x
    u, dudt = jvp(lambda z_, r_, t_: G(z_, r_, t_), (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
    target = (v - bc(t - r) * dudt).detach()
    err = ((u.float() - target.float()) ** 2).flatten(1).mean(1)
    w = 1.0 / (err.detach() + args.mf_c) ** args.mf_p          # MeanFlow adaptive weighting
    return (w * err).mean(), err.mean()


# ----------------------------------------------------------------------------- adversarial criteria


def rp(a, b):
    return F.softplus(-(a.float() - b.float())).mean()


def r1(D, x, t):
    x = x.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(D(x, t).float().sum(), x, create_graph=True)
    return g.float().pow(2).flatten(1).sum(1).mean()


def interval_pairs(n, device, min_gap):
    a, b = torch.rand(n, device=device), torch.rand(n, device=device)
    t, r = torch.maximum(a, b).clamp(min=min_gap), torch.minimum(a, b)
    r = torch.minimum(r, t - min_gap).clamp(min=0.0)
    return r, t


def adv_losses(variant, G, D, optD, x, eps, args, amp):
    """Runs args.n_d discriminator updates, returns (generator adversarial loss, stats)."""
    n, dev = x.shape[0], x.device
    if variant == "onestep":
        one, zero = torch.ones(n, device=dev), torch.zeros(n, device=dev)
        with amp():
            fake = eps - G(eps, zero, one)
        for _ in range(args.n_d):
            with amp():
                lD = rp(D(x, zero), D(fake.detach(), zero))
                if args.gp > 0:
                    lD = lD + args.gp * (r1(D, x, zero) + r1(D, fake.detach(), zero))
            optD.zero_grad(set_to_none=True); lD.backward(); optD.step()
        with amp():
            lG = rp(D(fake, zero), D(x, zero))
    elif variant == "endpoint":
        r, t = interval_pairs(n, dev, args.min_gap)
        perm = torch.randperm(n, device=dev)
        z_t = (1 - bc(t)) * x + bc(t) * eps
        z_real = (1 - bc(r)) * x[perm] + bc(r) * torch.randn_like(eps)   # independent sample at r (AFM)
        with amp():
            z_fake = z_t - bc(t - r) * G(z_t, r, t)
        for _ in range(args.n_d):
            with amp():
                lD = rp(D(z_real, r), D(z_fake.detach(), r))
                if args.gp > 0:
                    lD = lD + args.gp * (r1(D, z_real, r) + r1(D, z_fake.detach(), r))
            optD.zero_grad(set_to_none=True); lD.backward(); optD.step()
        with amp():
            lG = rp(D(z_fake, r), D(z_real, r))
    elif variant == "velocity":
        t = torch.rand(n, device=dev)
        z_t = (1 - bc(t)) * x + bc(t) * eps
        v, one = eps - x, torch.ones(n, device=dev)
        with amp():
            g = G(z_t, t, t)

        def djvp(tan):
            return jvp(lambda z_, t_: D(z_, t_), (z_t, t), (tan, one))

        for _ in range(args.n_d):
            with amp():
                d0, dv = djvp(v)
                _, dg = djvp(g.detach())
                lD = ((dv.float() - 1) ** 2).mean() + ((dg.float() + 1) ** 2).mean() + args.cp * (d0.float() ** 2).mean()
            optD.zero_grad(set_to_none=True); lD.backward(); optD.step()
        with amp():
            _, dg = djvp(g)
            lG = ((dg.float() - 1) ** 2).mean()
    elif variant == "interval":
        r, t = interval_pairs(n, dev, args.min_gap)
        z_t = (1 - bc(t)) * x + bc(t) * eps
        z_r = (1 - bc(r)) * x + bc(r) * eps                                # same conditional path (CAMF)
        dt = (t - r).float()
        with amp():
            z_hat = z_t - bc(t - r) * G(z_t, r, t)
        for _ in range(args.n_d):
            with amp():
                d_t, d_r, d_h = D(z_t, t).float(), D(z_r, r).float(), D(z_hat.detach(), r).float()
                lD = (((d_t - d_r) / dt - 1) ** 2).mean() + (((d_t - d_h) / dt + 1) ** 2).mean()
                lD = lD + args.cp * (d_t ** 2 + d_r ** 2 + d_h ** 2).mean()
            optD.zero_grad(set_to_none=True); lD.backward(); optD.step()
        with amp():
            lG = (((D(z_t, t).float() - D(z_hat, r).float()) / dt - 1) ** 2).mean()
    else:
        raise ValueError(variant)
    return lG, {"lossD": float(lD)}


# ----------------------------------------------------------------------------- training loop


def save(path, obj):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["A", "B"], required=True)
    p.add_argument("--variant", default="none", choices=["none", "onestep", "endpoint", "velocity", "interval"])
    p.add_argument("--init", default="", help="phase B: phase-A checkpoint")
    p.add_argument("--arch", default="cfm", choices=["cfm", "scratch"], help="cfm: start from the pretrained torchcfm UNet")
    p.add_argument("--cfm_ckpt", default="/content/cfm_cifar10_weights_step_400000.pt")
    p.add_argument("--target", default="teacher", choices=["teacher", "data"], help="MeanFlow target velocity")
    p.add_argument("--out", default="runs/A")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400000)
    p.add_argument("--max_hours", type=float, default=1e9)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=None, help="default 2e-4 (A) / 2e-5 (B)")
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=None, help="default 0.9999 (A) / 0.999 (B)")
    p.add_argument("--ch", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no_amp", action="store_true")
    # MeanFlow
    p.add_argument("--mu", type=float, default=-0.4)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--frac_equal", type=float, default=None, help="fraction of r = t samples (default 0.25 cfm / 0.75 scratch)")
    p.add_argument("--mf_p", type=float, default=1.0)
    p.add_argument("--mf_c", type=float, default=1e-3)
    # adversarial
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--n_d", type=int, default=2)
    p.add_argument("--lr_d", type=float, default=2e-4)
    p.add_argument("--d_ch", type=int, default=64)
    p.add_argument("--d_warmup", type=int, default=500)
    p.add_argument("--gp", type=float, default=0.1)
    p.add_argument("--cp", type=float, default=1e-3)
    p.add_argument("--min_gap", type=float, default=0.01)
    # bookkeeping
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--benchmark", type=int, default=0, help="run N steps, print steps/s, exit")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--fake_data", action="store_true")
    args = p.parse_args()
    cfm = args.arch == "cfm" and not args.tiny
    if args.lr is None:
        args.lr = (1e-4 if cfm else 2e-4) if args.phase == "A" else 2e-5
    if args.ema is None:
        args.ema = (0.999 if cfm else 0.9999) if args.phase == "A" else 0.999
    if args.frac_equal is None:
        args.frac_equal = 0.25 if cfm else 0.75

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    use_amp = device.type == "cuda" and not args.no_amp
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_amp else nullcontext
    os.makedirs(args.out, exist_ok=True)

    G, D, teacher = build(args, device)
    ema = build(args, device)[0] if args.arch != "cfm" or args.tiny else CFMFlowMap(load_cfm_unet(args.cfm_ckpt)).to(device)
    ema.load_state_dict(G.state_dict())
    ema.requires_grad_(False)
    adv = args.phase == "B" and args.variant != "none"
    betas = (0.9, 0.999) if args.phase == "A" else (0.0, 0.99)
    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=betas)
    optD = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.0, 0.99))
    print(f"G {count_params(G):.1f}M  D {count_params(D):.1f}M  device {device}  amp {use_amp}  code {git_rev()}", flush=True)

    ckpt_path = os.path.join(args.out, "ckpt.pt")
    step = 0
    if os.path.exists(ckpt_path) and not args.benchmark:
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        G.load_state_dict(ck["G"]); ema.load_state_dict(ck["ema"]); optG.load_state_dict(ck["optG"])
        if "D" in ck:
            D.load_state_dict(ck["D"]); optD.load_state_dict(ck["optD"])
        step = ck["step"]
        print(f"resumed from step {step}", flush=True)
    elif args.phase == "B" and not args.benchmark:
        assert args.init, "phase B needs --init"
        ck = torch.load(args.init, map_location=device, weights_only=True)
        G.load_state_dict(ck["ema"]); ema.load_state_dict(ck["ema"])
        print(f"phase B init from {args.init} (phase-A step {ck['step']})", flush=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "code": git_rev()}, f, indent=1)

    it = data_iter(args, device)
    t0, t_last, s_last = time.time(), time.time(), step
    total = args.benchmark if args.benchmark else args.steps
    logf = open(os.path.join(args.out, "log.jsonl"), "a")
    status = "done"
    t_bench = time.time()
    while step < total:
        x = next(it)
        eps = torch.randn_like(x)
        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in optG.param_groups:
            g["lr"] = lr
        with amp():
            lmf, mse = meanflow_loss(G, x, eps, args, teacher)
        loss, st = lmf, {}
        if adv:
            lG, st = adv_losses(args.variant, G, D, optD, x, eps, args, amp)
            if step >= args.d_warmup or args.benchmark:
                loss = lmf + args.lam * lG
        optG.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
        optG.step()
        with torch.no_grad():
            for pe, pg in zip(ema.parameters(), G.parameters()):
                pe.lerp_(pg, 1 - args.ema)
        step += 1

        if step % args.log_every == 0 or (args.benchmark and step == total):
            now = time.time()
            sps = (step - s_last) / (now - t_last)
            t_last, s_last = now, step
            rec = {"step": step, "mf_mse": float(mse), "gnorm": float(gn), "lr": lr, "steps_per_s": round(sps, 2),
                   "hours": round((now - t0) / 3600, 3), **st}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(json.dumps(rec), flush=True)
            if not math.isfinite(float(mse)):
                status = "nan"
                break
        if args.benchmark:
            if step == 5:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_bench = time.time()
            continue
        timeout = (time.time() - t0) / 3600 > args.max_hours
        if step % args.save_every == 0 or step == total or timeout:
            save(ckpt_path, {"G": G.state_dict(), "ema": ema.state_dict(), "optG": optG.state_dict(),
                             "D": D.state_dict(), "optD": optD.state_dict(), "step": step, "args": vars(args)})
        if timeout:
            status = "timeout"
            break
    if args.benchmark:
        if device.type == "cuda":
            torch.cuda.synchronize()
        sps = (step - 5 if step > 5 else step) / (time.time() - t_bench)
        mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
        print(f"BENCHMARK phase {args.phase} variant {args.variant}: {sps:.2f} steps/s, "
              f"{3600 * sps:.0f} steps/h (batch {args.batch}), peak mem {mem:.1f} GB", flush=True)
        return
    if status == "done":
        open(os.path.join(args.out, "DONE"), "w").write(str(step))
    print(f"STATUS {status} at step {step}", flush=True)


if __name__ == "__main__":
    main()
