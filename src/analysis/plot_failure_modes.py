#!/usr/bin/env python3
"""Failure modes of the ablation: outcome of the 216 final-evaluation episodes
(72 tasks x 3 seeds) of each experiment E0-E6, split into success / back-and-forth /
pushing against the wall / other failure.

    python analysis/plot_failure_modes.py        (from src/)

Reads results/ablation/E*/seed*/final_eval_tasks.csv and writes
figures/fig09_failure_modes.{png,pdf,csv}.

Failure classification (same rule as analysis/analyze_long_routes.py):
  contacts / steps > 50 %              -> pushing against the wall
  else oscillations / steps > 50 %     -> back-and-forth (back onto the t-2 position)
  else                                 -> other (longer loop, too slow)
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ABL = ROOT / "results" / "ablation"
OUT = ROOT / "figures"
EXPS = ["E0", "E1", "E2", "E3", "E4", "E5", "E6"]
LABELS = {"E0": "E0\nbase", "E1": "E1\n+osc.", "E2": "E2\n+mem.", "E3": "E3\nosc.+mem.",
          "E4": "E4\n+reward", "E5": "E5\n+guid.", "E6": "E6\n+aug.+curr."}
CATS = [("success", "Success", "#257de0"),
        ("loop", "Failure: back-and-forth (>50% of steps)", "#f47230"),
        ("wall", "Failure: pushing against wall (>50% of steps)", "#00b894"),
        ("other", "Failure: other (longer loop, too slow)", "#f2a600")]
TEXT, TEXT2, SURFACE = "#191919", "#666666", "#ffffff"


def classify(r: dict) -> str:
    if r["success"] in ("1", "True"):
        return "success"
    steps = max(1.0, float(r["steps"]))
    if float(r["contacts"]) / steps > 0.5:
        return "wall"
    if float(r["oscillations"]) / steps > 0.5:
        return "loop"
    return "other"


def main():
    counts = {e: {c: 0 for c, _, _ in CATS} for e in EXPS}
    for e in EXPS:
        for seed_dir in sorted((ABL / e).glob("seed*")):
            for r in csv.DictReader((seed_dir / "final_eval_tasks.csv").open(encoding="utf-8")):
                counts[e][classify(r)] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fig09_failure_modes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "n_episodes", *[c for c, _, _ in CATS]])
        for e in EXPS:
            w.writerow([e, sum(counts[e].values()), *[counts[e][c] for c, _, _ in CATS]])

    plt.rcParams.update({"font.size": 9, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "pdf.fonttype": 42, "axes.edgecolor": TEXT2})
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = range(len(EXPS))
    bottom = [0.0] * len(EXPS)
    for key, label, color in CATS:
        vals = [100.0 * counts[e][key] / sum(counts[e].values()) for e in EXPS]
        ax.bar(x, vals, bottom=bottom, width=0.62, color=color, label=label,
               edgecolor=SURFACE, linewidth=1.5)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 7:  # label only segments large enough
                ax.text(i, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7.5,
                        color=SURFACE if key == "success" else TEXT)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(list(x), [LABELS[e] for e in EXPS], fontsize=8, color=TEXT)
    ax.set_ylabel("Episodes (% of 216)", color=TEXT)
    ax.set_ylim(0, 100)
    ax.tick_params(colors=TEXT2, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False,
              fontsize=7.5, labelcolor=TEXT)
    fig.text(0.01, 0.005, "Ablation, 3 training arteries, 72 tasks x 3 seeds per experiment, greedy policy.",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(OUT / f"fig09_failure_modes.{ext}", **kw)
    for e in EXPS:
        print(e, counts[e])


if __name__ == "__main__":
    main()
