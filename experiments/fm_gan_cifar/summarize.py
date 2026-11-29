"""Collect eval_n*.json under a root folder into a table and two plots.

  python summarize.py /content/drive/MyDrive/fmgan_cifar --n 10000
Writes <root>/summary_n{n}.md, fid_vs_nfe_n{n}.png, fid_minus_none_n{n}.png
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"base": "#1c2027", "none": "#676c76", "onestep": "#2659b0", "endpoint": "#c27c0e",
          "velocity": "#5a8f3a", "interval": "#ad4236"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--n", type=int, default=10000)
    a = p.parse_args()
    rows = {}
    for f in sorted(glob.glob(os.path.join(a.root, "**", f"eval_n{a.n}.json"), recursive=True)):
        r = json.load(open(f))
        name = {"A": "base", "teacher": "teacher"}.get(r["phase"], os.path.basename(os.path.dirname(f)))
        rows[name] = {int(k): v for k, v in r["fid"].items()} | {"step": r["step"]}
    if not rows:
        print("no eval files found"); return
    nfes = sorted({k for r in rows.values() for k in r if isinstance(k, int)})
    lines = ["| run | step | " + " | ".join(f"FID NFE {k}" for k in nfes) + " |", "|---" * (2 + len(nfes)) + "|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['step']} | " + " | ".join(f"{r.get(k, float('nan')):.2f}" for k in nfes) + " |")
    md = "\n".join(lines)
    print(md)
    open(os.path.join(a.root, f"summary_n{a.n}.md"), "w").write(md + "\n")

    def color(name):
        for k, c in COLORS.items():
            if name == k or name.endswith(k) or k in name:
                return c
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, r in rows.items():
        ax.plot(nfes, [r.get(k) for k in nfes], marker="o", label=name, color=color(name))
    ax.set_xscale("log", base=2); ax.set_xticks(nfes); ax.set_xticklabels(nfes)
    ax.set_xlabel("NFE"); ax.set_ylabel(f"FID ({a.n // 1000}k)"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(a.root, f"fid_vs_nfe_n{a.n}.png"), dpi=100); plt.close()

    ref = next((r for n, r in rows.items() if n.endswith("none")), None)
    if ref:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, r in rows.items():
            if name.endswith("none") or name in ("base", "teacher"):
                continue
            ax.plot(nfes, [r.get(k, float("nan")) - ref.get(k, float("nan")) for k in nfes], marker="o", label=name,
                    color=color(name))
        ax.axhline(0, color="#999", lw=1)
        ax.set_xscale("log", base=2); ax.set_xticks(nfes); ax.set_xticklabels(nfes)
        ax.set_xlabel("NFE"); ax.set_ylabel("FID − FID(none)   (below 0 = better)"); ax.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(a.root, f"fid_minus_none_n{a.n}.png"), dpi=100); plt.close()


if __name__ == "__main__":
    main()
