"""Evaluate a checkpoint: FID (clean-fid, CIFAR-10 train statistics) at several NFEs + sample grids.

  python evaluate.py --ckpt runs/B_interval/ckpt.pt --nfe 1,2,4,8 --n 10000
  python evaluate.py --ckpt ... --n 50000            # final numbers

Writes <ckpt dir>/eval_n{n}.json and <ckpt dir>/samples_nfe{k}.png.
The same noise seed is used for every checkpoint, so runs are compared on identical noise.
"""
import argparse
import json
import os
import shutil
import tempfile
import time

import numpy as np
import torch
from PIL import Image

from models import CFMFlowMap, FlowMapUNet, load_cfm_unet


@torch.no_grad()
def sample(G, z, nfe):
    n = z.shape[0]
    ts = torch.linspace(1, 0, nfe + 1, device=z.device)
    for k in range(nfe):
        t = torch.full((n,), float(ts[k]), device=z.device)
        r = torch.full((n,), float(ts[k + 1]), device=z.device)
        z = z - (t - r)[:, None, None, None] * G(z, r, t)
    return z


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def grid(imgs, path, rows=8):
    n, h, w, c = imgs.shape
    cols = n // rows
    g = imgs[: rows * cols].reshape(rows, cols, h, w, c).transpose(0, 2, 1, 3, 4).reshape(rows * h, cols * w, c)
    Image.fromarray(g).resize((cols * w * 2, rows * h * 2), Image.NEAREST).save(path)


def load(ckpt, device, cfm_ckpt=None):
    if ckpt == "teacher":                       # pretrained velocity model, sampled with plain Euler
        G = CFMFlowMap(load_cfm_unet(cfm_ckpt))
        return G.to(device).eval(), 0, {"phase": "teacher", "variant": "euler"}
    ck = torch.load(ckpt, map_location=device, weights_only=True)
    a = ck["args"]
    if a.get("arch") == "cfm" and not a.get("tiny"):
        G = CFMFlowMap(load_cfm_unet(cfm_ckpt or a["cfm_ckpt"]))
    elif a.get("tiny"):
        G = FlowMapUNet(ch=32, mult=(1, 2), nres=1, attn_res=())
    else:
        G = FlowMapUNet(ch=a["ch"], mult=(1, 2, 2), nres=2, attn_res=(8,), dropout=0.0)
    G.load_state_dict(ck["ema"])
    return G.to(device).eval(), ck["step"], a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--nfe", default="1,2,4,8")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cfm_ckpt", default="/content/cfm_cifar10_weights_step_400000.pt")
    p.add_argument("--out_dir", default="", help="default: the checkpoint's folder (required for --ckpt teacher)")
    p.add_argument("--no_fid", action="store_true", help="only write sample grids (for smoke tests)")
    args = p.parse_args()
    device = torch.device(args.device)
    G, step, targs = load(args.ckpt, device, args.cfm_ckpt)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(out_dir, exist_ok=True)
    use_amp = device.type == "cuda"
    res = {"ckpt": args.ckpt, "step": step, "phase": targs["phase"], "variant": targs.get("variant"), "n": args.n, "fid": {}}
    for k in [int(v) for v in args.nfe.split(",")]:
        gen = torch.Generator(device=device).manual_seed(args.seed)
        t0 = time.time()
        tmp = tempfile.mkdtemp(prefix=f"gen_nfe{k}_")
        idx = 0
        while idx < args.n:
            b = min(args.batch, args.n - idx)
            z = torch.randn(b, 3, 32, 32, device=device, generator=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                x = sample(G, z, k).float()
            imgs = to_uint8(x)
            if idx == 0:
                grid(imgs[:64], os.path.join(out_dir, f"samples_nfe{k}.png"))
            for im in imgs:
                Image.fromarray(im).save(os.path.join(tmp, f"{idx:06d}.png"))
                idx += 1
            if idx % 2000 < b or idx == args.n:
                print(f"  NFE {k}: generated {idx}/{args.n} images ({time.time() - t0:.0f}s)", flush=True)
        if not args.no_fid:
            from cleanfid import fid
            print(f"  NFE {k}: computing FID (first run downloads Inception and CIFAR-10 statistics) ...", flush=True)
            score = fid.compute_fid(tmp, dataset_name="cifar10", dataset_res=32, dataset_split="train",
                                    mode="clean", device=device, verbose=False, num_workers=args.workers)
            res["fid"][k] = float(score)
            print(f"step {step}  NFE {k}  FID {score:.2f}  ({time.time() - t0:.0f}s)", flush=True)
        shutil.rmtree(tmp)
    path = os.path.join(out_dir, f"eval_n{args.n}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
