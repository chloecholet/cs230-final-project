#!/usr/bin/env python3
"""Generalization figures (figures 10 and 11 of the report).

    python analysis/plot_generalization.py        (from src/)

Inputs:
  results/heldout/HO-*/seed*/           leave-one-out on the 3 aortas (absolute units)
  results/generalization/L5-*/seed*/    leave-one-out on the 5 arteries (radius-normalized)
  results/long_routes/E5-long/seed*/    trained on the 3 aortas, 600k steps

Outputs (figures/):
  fig10_heldout_per_aorta.{png,pdf}: for each aorta, success when trained on it
      (E5-long) vs when it is held out (HO, greedy, then + anti-loop rule).
  fig11_leave_one_out_seen_vs_unseen.{png,pdf,csv}: one point per L5 run (seed):
      mean success on the 4 training arteries (x) vs on the held-out artery (y), last.pt.

E5-long and HO have different budgets (600k vs 400k steps) and not exactly the same
tasks, so the comparison in figure 10 is indicative, not paired.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HO = ROOT / "results" / "heldout"
L5 = ROOT / "results" / "generalization"
E5L = ROOT / "results" / "long_routes" / "E5-long"
OUT = ROOT / "figures"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
AORTAS = ["0028", "0029", "0030"]


def success(path: Path, model: str | None = None) -> float:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if model is not None:
        rows = [r for r in rows if r["model_id"] == model]
    return 100.0 * np.mean([float(r["success"]) for r in rows])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig10():
    series = [
        ("Trained on this aorta (E5-long, greedy)", BLUE,
         lambda a: [success(E5L / f"seed{s}" / "final_eval_tasks.csv", a) for s in range(3)]),
        ("Held out (HO, greedy)", ORANGE,
         lambda a: [success(HO / f"HO-{a}" / f"seed{s}" / "heldout_test_last_tasks.csv") for s in range(3)]),
        ("Held out + anti-loop rule (hand-coded)", AQUA,
         lambda a: [success(HO / f"HO-{a}" / f"seed{s}" / "heldout_test_last_antiloop_tasks.csv")
                    for s in range(3)]),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    width, gap = 0.26, 0.02
    x = np.arange(len(AORTAS))
    for i, (label, color, fn) in enumerate(series):
        pos = x + (i - 1) * (width + gap)
        vals = [fn(a) for a in AORTAS]
        means = [np.mean(v) for v in vals]
        ax.bar(pos, means, width, color=color, label=label, zorder=2)
        for p, v, m in zip(pos, vals, means):
            ax.scatter([p] * len(v), v, s=14, color=TEXT, zorder=3, edgecolor=SURFACE, linewidth=0.6)
            ax.text(p, min(m, 100) + 3 if max(v) < m + 3 else max(v) + 3, f"{m:.0f}", ha="center",
                    va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x, [f"Aorta {a}" for a in AORTAS], color=TEXT)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Success rate on this aorta (%)", color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False, fontsize=8.5)
    fig.text(0.01, 0.005, "Bars = mean, dots = 3 seeds. E5-long: 3 aortas, 600k steps; HO: other 2 aortas, "
             "400k steps; task sets not identical.", fontsize=6.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig10_heldout_per_aorta.{ext}", facecolor=SURFACE)
    plt.close(fig)


def fig11():
    groups = [("aorta", "Held-out aorta (0028 / 0029 / 0030)", BLUE),
              ("0082", "Held-out pulmonary (0082)", AQUA),
              ("0050", "Held-out cerebral (0050)", ORANGE)]
    markers = {"0028": "o", "0029": "s", "0030": "^", "0050": "D", "0082": "P"}
    pts = []
    for d in sorted(L5.glob("L5-*/seed*")):
        test = d.parent.name.split("-")[1]
        seen = success(d / "final_eval_tasks.csv")
        unseen = success(d / "heldout_test_last_tasks.csv")
        pts.append((test, seen, unseen))
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.plot([0, 100], [0, 100], color=TEXT2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(88, 92, "unseen = seen", rotation=45, fontsize=7.5, color=TEXT2, ha="center", va="center")
    for key, label, color in groups:
        sel = [p for p in pts if (p[0] in AORTAS) == (key == "aorta") and (key == "aorta" or p[0] == key)]
        for test, s, u in sel:
            ax.scatter(s, u, s=60 if test == "0082" else 46, marker=markers[test], color=color, edgecolor=SURFACE, linewidth=1.2,
                       zorder=3)
        if key != "aorta":
            ax.scatter([], [], s=46, marker=markers[key], color=color, label=label)
        else:
            for t in AORTAS:
                ax.scatter([], [], s=46, marker=markers[t], color=color, label=f"Held-out aorta {t}")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Success on the 4 training arteries (%)", color=TEXT)
    ax.set_ylabel("Success on the held-out artery (%)", color=TEXT)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)
    fig.text(0.01, 0.005, "One point per run (5 held-out choices x 3 seeds), greedy policy, last.pt, "
             "radius-normalised simulator, 400k steps.", fontsize=6.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig11_leave_one_out_seen_vs_unseen.{ext}", facecolor=SURFACE)
    plt.close(fig)
    with (OUT / "fig11_leave_one_out_seen_vs_unseen.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["held_out_artery", "seen_success_pct", "unseen_success_pct"])
        for test, s, u in pts:
            w.writerow([test, f"{s:.1f}", f"{u:.1f}"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig10()
    fig11()
    print(f"Figures written to {OUT}")
