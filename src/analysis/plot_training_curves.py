#!/usr/bin/env python3
"""Training curves of one run, from <run_dir>/{train_episodes,validation_history}.csv.

  python analysis/plot_training_curves.py ../results/milestone_pilot
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    folder = args.run_dir
    train = read_rows(folder / "train_episodes.csv")
    val = read_rows(folder / "validation_history.csv")

    x = np.asarray([int(r["global_steps"]) for r in train])
    ret = np.asarray([float(r["episode_return"]) for r in train])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.scatter(x, ret, s=8, alpha=0.35, label="Episode return")
    if len(ret) >= 5:
        w = min(30, len(ret))
        ax.plot(x[w-1:], np.convolve(ret, np.ones(w)/w, mode="valid"),
                label=f"Moving average ({w} episodes)")
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Cumulative reward")
    ax.set_title("Training: return per episode")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "training_returns.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    models = sorted(set(r["model_id"] for r in val))
    for model in models:
        data = [r for r in val if r["model_id"] == model]
        xv = [int(r["step"]) for r in data]
        yv = [100*float(r["success_rate"]) for r in data]
        ax.plot(xv, yv, marker=".", label=model)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-2, 102)
    ax.set_title("Fixed validation on the training arteries")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "validation_success.png", dpi=160)
    plt.close(fig)
    print("Figures:", folder / "training_returns.png", "and", folder / "validation_success.png")


if __name__ == "__main__":
    main()
