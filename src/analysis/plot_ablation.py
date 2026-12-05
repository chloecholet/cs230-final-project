#!/usr/bin/env python3
"""Ablation figure: final success rate of E0-E6 (bar = mean, dot = seed).

  python analysis/plot_ablation.py                      # reads ../results/ablation
  python analysis/plot_ablation.py --root ../results/ablation --out-name ablation_final_success

Writes <root>/<out-name>.png (300 dpi) and <root>/<out-name>.pdf (vector).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import COLOR, load_runs

TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"

LABELS = {
    "E0": "E0: Original DDQN (DRIFT removed)",
    "E1": "E1: E0 + oscillation penalty (0.1)",
    "E2": "E2: E0 + memory (last displacement)",
    "E3": "E3: E0 + oscillation penalty + memory",
    "E4": "E4: E3 + rescaled reward",
    "E5": "E5: E4 + centerline guidance",
    "E6": "E6: E5 + D4 augmentation + curriculum",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "results" / "ablation"))
    p.add_argument("--out-name", default="ablation_final_success")
    args = p.parse_args()
    root = Path(args.root)
    data = load_runs(root)
    exps = [e for e in LABELS if e in data]
    if not exps:
        raise SystemExit(f"No finished runs in {root}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42,  # embed TrueType fonts (editable text in the PDF)
    })
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    n_seeds = set()
    for i, exp in enumerate(exps):
        vals = np.array([r["final"]["success_rate"] for r in data[exp].values()]) * 100
        n_seeds.add(len(vals))
        ax.bar(i, vals.mean(), width=0.62, color=COLOR[exp], edgecolor=SURFACE, linewidth=2, zorder=2)
        ax.scatter(np.full(len(vals), i), vals, s=30, color=TEXT, edgecolor=SURFACE,
                   linewidth=1.2, zorder=3)
        sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
        ax.text(i, max(vals.mean(), vals.max()) + 2.5, f"{vals.mean():.0f}%\n±{sd:.0f}",
                ha="center", va="bottom", color=TEXT, fontsize=8.5, linespacing=1.1)

    ax.set_xticks(range(len(exps)), exps, fontsize=10)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Success rate, final evaluation (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    seeds_txt = f"n = {n_seeds.pop()}" if len(n_seeds) == 1 else "per seed"
    handles = [Patch(facecolor=COLOR[e], edgecolor="none", label=LABELS[e]) for e in exps]
    handles.append(Line2D([], [], marker="o", linestyle="none", markersize=5.5,
                          markerfacecolor=TEXT, markeredgecolor=SURFACE,
                          label=f"Individual seed ({seeds_txt}); bar = mean"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5,
               handlelength=1.2, columnspacing=1.6, labelcolor=TEXT, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.19, 1, 1))

    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        path = root / f"{args.out_name}.{ext}"
        fig.savefig(path, **kw)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
