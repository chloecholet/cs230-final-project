#!/usr/bin/env python3
"""Figures for E5-long (run AFTER analysis/analyze_long_routes.py).

From src/:
    python analysis/plot_long_routes.py

Reads the cached evaluations (../results/long_routes/analysis/eval_*.csv) and writes, as PNG and PDF:
  fig_success_vs_distance : success vs start distance, E5 vs E5-long
  fig_action_selection    : greedy DQN vs 5 % random vs anti-loop (success | contacts)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC))
OUT = SRC.parent / "results" / "long_routes" / "analysis"
SEEDS = [0, 1, 2]

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e4e3df", "#ffffff"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.linewidth": 1,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": TEXT,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def distance_labels() -> list[str]:
    import train_dqn as D
    import experiments as R
    a = D.parse_args([*R.COMMON, *R.EXPERIMENTS["E5-long"][1], "--out", "x"])
    return [f"{d:g} cm" for d in a.final_eval_distances_mm] + ["full"]


def load(exp: str, method: str, labels: list[str]) -> dict:
    data = {}
    for s in SEEDS:
        path = OUT / f"eval_{exp}_{method}_seed{s}.csv"
        if not path.is_file():
            sys.exit(f"Missing file: {path}\nRun first: python analysis/analyze_long_routes.py")
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        for i, r in enumerate(rows):
            r["req"] = labels[i % len(labels)]
        data[s] = rows
    return data


def success(data, pred=lambda r: True) -> np.ndarray:
    return np.array([100 * np.mean([int(r["success"]) for r in data[s] if pred(r)]) for s in SEEDS])


def contacts_success(data) -> np.ndarray:
    out = []
    for s in SEEDS:
        ok = [r for r in data[s] if r["success"] == "1"]
        out.append(100 * sum(int(r["contacts"]) for r in ok) / sum(int(r["steps"]) for r in ok))
    return np.array(out)


def save(fig, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {OUT / name}.png / .pdf")


def fig_success_vs_distance(labels):
    series = [("E5 (trained on 2–12 cm starts)", load("E5", "greedy", labels), BLUE),
              ("E5-long (trained up to full routes)", load("E5-long", "greedy", labels), ORANGE)]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    rng = np.random.default_rng(0)
    for name, data, color in series:
        per = np.array([success(data, lambda r, k=k: r["req"] == k) for k in labels])  # (distance, seeds)
        mean, sd = per.mean(1), per.std(1, ddof=1)
        ax.errorbar(x, mean, yerr=sd, color=color, lw=2, marker="o", ms=7, capsize=3,
                    capthick=1.2, elinewidth=1.2, markeredgecolor=SURFACE, markeredgewidth=2,
                    label=name, zorder=3)
        for i in range(len(labels)):  # one small dot per seed
            ax.scatter(x[i] + rng.uniform(-0.07, 0.07, len(SEEDS)), per[i], s=12, color=color,
                       alpha=0.35, linewidths=0, zorder=2)
        ax.annotate(f"{mean[-1]:.0f}%", (x[-1], mean[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    ax.set_xticks(x, [l if l != "40 cm" else "40 cm*" for l in labels[:-1]] + ["Full route"])
    ax.set_xlim(-0.3, len(labels) - 0.5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Start distance from target (along the vessel)")
    ax.set_title("Success rate vs. start distance", loc="left", fontsize=11, color=TEXT, pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5,
              handlelength=1.6, borderaxespad=0.2)
    fig.text(0.01, -0.04, "Final evaluation on the 3 training arteries, greedy policy. Mean ± 1 SD over "
             "3 seeds (dots = seeds), 24 routes per seed and distance.\n* Capped at route length "
             "(mean 31 cm).", fontsize=7.5, color=TEXT2, va="top")
    fig.tight_layout()
    save(fig, "fig_success_vs_distance")


def fig_action_selection(labels):
    methods = [("DQN\n(greedy)", "greedy"), ("ε = 0.05\nat test time", "eps05"),
               ("DQN +\nanti-loop rule", "antiloop")]
    data = {m: load("E5-long", m, labels) for _, m in methods}
    panels = [("Success rate (%)", lambda d: success(d), (0, 105), "{:.1f}%"),
              ("Wall contacts per 100 steps\n(successful routes)", contacts_success, None, "{:.2f}")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    x = np.arange(len(methods))
    for ax, (title, fn, ylim, fmt) in zip(axes, panels):
        vals = np.array([fn(data[m]) for _, m in methods])           # (methods, seeds)
        mean, sd = vals.mean(1), vals.std(1, ddof=1)
        ax.bar(x, mean, width=0.55, color=ORANGE, linewidth=0, zorder=2)
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=TEXT2, elinewidth=1, capsize=3, zorder=3)
        for i in range(len(methods)):
            ax.annotate(fmt.format(mean[i]), (x[i], mean[i] + sd[i]), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(x, [n for n, _ in methods], fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(0, (mean + sd).max() * 1.25)
    fig.text(0.01, -0.02, "E5-long, final evaluation (120 routes × 3 seeds). Mean ± 1 SD over seeds. "
             "The anti-loop rule is hand-coded (not learned).", fontsize=7.5, color=TEXT2, va="top")
    fig.tight_layout()
    save(fig, "fig_action_selection")


if __name__ == "__main__":
    labels = distance_labels()
    print("Figures:")
    fig_success_vs_distance(labels)
    fig_action_selection(labels)
