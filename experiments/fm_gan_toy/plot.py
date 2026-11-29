"""Plot results of toy2d.py.

usage: python plot.py results_dir
writes samples.png (variants x NFE), metrics.png (metric vs NFE), grad_interval.png, summary.md
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy2d  # noqa: E402

COLORS = {"none": "#676c76", "onestep": "#2659b0", "endpoint": "#c27c0e", "velocity": "#5a8f3a", "interval": "#ad4236"}
NFES = [1, 2, 4, 8]


def agg(runs, var, nfe, key):
    vals = [r["final"][str(nfe)][key] for r in runs[var].values() if key in r["final"][str(nfe)]]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (np.nan, np.nan)


def main(d):
    res = json.load(open(os.path.join(d, "results.json")))
    runs = res["runs"]
    variants = [v for v in ["none", "onestep", "endpoint", "velocity", "interval"] if v in runs]
    seed = sorted(runs[variants[0]].keys())[0]

    # samples grid
    fig, axes = plt.subplots(len(variants), len(NFES), figsize=(3 * len(NFES), 3 * len(variants)))
    for i, v in enumerate(variants):
        G = toy2d.FlowMap()
        G.load_state_dict(torch.load(os.path.join(d, f"G_{v}_s{seed}.pt"), map_location="cpu"))
        for j, k in enumerate(NFES):
            s = toy2d.sample(G, 3000, k, "cpu", torch.Generator().manual_seed(0))
            ax = axes[i, j]
            ax.scatter(s[:, 0], s[:, 1], s=1, c=COLORS[v])
            ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"NFE {k}")
            if j == 0:
                ax.set_ylabel(v)
    plt.tight_layout(); plt.savefig(os.path.join(d, "samples.png"), dpi=80); plt.close()

    # metrics vs NFE
    keys = [k for k in ["precision", "modes", "w2", "mmd"] if k in runs[variants[0]][seed]["final"]["1"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 3.6))
    for ax, key in zip(axes, keys):
        for v in variants:
            m = [agg(runs, v, k, key) for k in NFES]
            ax.errorbar(NFES, [a for a, _ in m], yerr=[b for _, b in m], label=v, color=COLORS[v], marker="o", capsize=3)
        ax.set_xscale("log", base=2); ax.set_xticks(NFES); ax.set_xticklabels(NFES)
        ax.set_title(key + (" ↑" if key in ("precision", "modes") else " ↓")); ax.set_xlabel("NFE")
    axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(d, "metrics.png"), dpi=80); plt.close()

    # gradient vs interval length
    gv = {v: runs[v][seed].get("grad_vs_interval") for v in variants}
    gv = {v: g for v, g in gv.items() if g}
    if gv:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for v, g in gv.items():
            ax.plot(list(g.keys()), list(g.values()), marker="o", label=v, color=COLORS[v])
        ax.set_yscale("log"); ax.set_xlabel("interval t - r"); ax.set_title("|d L_adv / d u|"); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(d, "grad_interval.png"), dpi=80); plt.close()

    # markdown summary
    lines = ["| variant | " + " | ".join(f"NFE {k} {key}" for key in keys[:2] for k in NFES) + " |",
             "|---" * (1 + 2 * len(NFES)) + "|"]
    for v in ["base"] + variants:
        if v == "base":
            row = []
            for key in keys[:2]:
                for k in NFES:
                    vals = [r[str(k)].get(key, np.nan) for r in runs["base"].values()]
                    row.append(f"{np.mean(vals):.3f}")
        else:
            row = [f"{agg(runs, v, k, key)[0]:.3f}" for key in keys[:2] for k in NFES]
        lines.append(f"| {v} | " + " | ".join(row) + " |")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
