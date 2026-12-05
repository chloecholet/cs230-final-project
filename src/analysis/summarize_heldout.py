#!/usr/bin/env python3
"""Summary of the tests on unseen arteries: seen vs unseen.

From src/:
    python analysis/summarize_heldout.py                                  # ../results/heldout
    python analysis/summarize_heldout.py --root ../results/generalization  # L5-* and RZ

Experiment families (experiment folder name):
  HO-<m> : leave-one-out over the 3 aortas (absolute units)
  L5-<m> : leave-one-out over the 5 arteries (radius-normalized)
  RZ     : radius-normalized, trained on 3 aortas, tested on 0050 + 0082
Each run compares, with the SAME checkpoint (last.pt):
  - seen   : final_eval_tasks.csv        (training arteries, new tasks)
  - unseen : heldout_test_last_tasks.csv (test artery or arteries)
plus best.pt (heldout_test_tasks.csv, when evaluated) and the anti-loop rule
(*_antiloop_*), reported separately (hand-written rule).

Writes to <root>/: heldout_summary.txt, heldout_by_task.csv,
fig_<family>_vs_distance.png / .pdf.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent.parent / "results" / "heldout"
DISTANCES = [3, 10, 20, 40]          # order of the 'local' starts in build_fixed_tasks
BINS = ["3 cm", "10 cm", "20 cm", "40 cm*", "Full route"]
SOURCES = {                           # name -> (file, fallback file)
    "seen": ("final_eval_tasks.csv", None),
    "unseen": ("heldout_test_last_tasks.csv", "heldout_test_tasks.csv"),
    "unseen_best": ("heldout_test_tasks.csv", None),
    "seen_antiloop": ("final_eval_antiloop_tasks.csv", None),
    "unseen_antiloop": ("heldout_test_last_antiloop_tasks.csv", "heldout_test_antiloop_tasks.csv"),
}
ANATOMY = {"0028": "aorta", "0029": "aorta", "0030": "aorta", "0050": "cerebral", "0082": "pulmonary"}
FAMILY_TITLE = {
    "HO": "Leave-one-artery-out on 3 abdominal aortas",
    "L5": "Leave-one-artery-out on 5 arteries (radius-normalised)",
    "RZ": "Radius-normalised, trained on 3 aortas, tested on 0050 + 0082",
}


def read_tasks(path: Path) -> list[dict]:
    """Read a *_tasks.csv and recover the REQUESTED start distance of each task.

    Tasks are written in build_fixed_tasks order: for each outlet, the requested
    starts (3, 10, 20, 40, capped at the route length when longer), then the full route.
    """
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    count = defaultdict(int)
    for r in rows:
        key = (r["model_id"], r["target_node"])
        if r["start_mode"] == "full":
            r["bin"] = "Full route"
        else:
            i = count[key]
            count[key] += 1
            r["bin"] = BINS[i] if i < len(DISTANCES) else f"{float(r['start_distance_mm']):.0f} cm"
        for k in ("success", "steps", "contacts", "oscillations"):
            r[k] = int(float(r[k]))
    return rows


def family(exp: str) -> str:
    return exp.split("-")[0]


def load(root: Path) -> dict:
    """{(experiment, seed): {source: rows}} for finished runs."""
    runs = {}
    for exp_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for seed_dir in sorted(exp_dir.glob("seed*")):
            data = {}
            for name, (main, fallback) in SOURCES.items():
                path = seed_dir / main
                if not path.is_file() and fallback:
                    path = seed_dir / fallback
                if path.is_file():
                    data[name] = read_tasks(path)
            if "seen" in data and "unseen" in data:
                runs[(exp_dir.name, int(seed_dir.name[4:]))] = data
    return runs


def rate(rows, **where) -> float | None:
    sel = [r["success"] for r in rows if all(r.get(k) == v for k, v in where.items())]
    return float(np.mean(sel)) if sel else None


def per_100(rows, key) -> float | None:
    ok = [r for r in rows if r["success"]]
    steps = sum(r["steps"] for r in ok)
    return 100.0 * sum(r[key] for r in ok) / steps if steps else None


def ms(values, scale=100.0, digits=1) -> str:
    v = [x for x in values if x is not None]
    if not v:
        return "—"
    sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
    return f"{np.mean(v)*scale:.{digits}f} ± {sd*scale:.{digits}f}"


def only(rows, model):
    return [r for r in rows if r["model_id"] == model]


def summarize(root: Path):
    runs = load(root)
    if not runs:
        raise SystemExit(f"No finished run with a held-out test in {root}")
    exps = sorted({e for e, _ in runs})
    out = [f"Unseen arteries: {root.name}\n",
           f"Finished runs: {len(runs)} ({', '.join(exps)}). Mean ± std over seeds. "
           "Seen = training arteries, unseen = test artery, same checkpoint (last.pt).\n",
           "1. Success by test artery (%)\n",
           "| Experiment | Test artery | Trained on | Seen | Unseen | Unseen, full route | "
           "Unseen (best.pt) | Unseen + anti-loop* | Contacts/100 (unseen, successes) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for exp in exps:
        keys = [k for k in runs if k[0] == exp]
        tested = sorted({r["model_id"] for k in keys for r in runs[k]["unseen"]})
        trained = ", ".join(sorted({r["model_id"] for k in keys for r in runs[k]["seen"]}))
        for m in tested:
            col = lambda src, **w: [rate(only(runs[k].get(src, []), m), **w) for k in keys]
            seen = [rate(runs[k]["seen"]) for k in keys]
            contacts = [per_100(only(runs[k]["unseen"], m), "contacts") for k in keys]
            out.append(f"| {exp} | {m} ({ANATOMY.get(m, '?')}) | {trained} | {ms(seen)} | {ms(col('unseen'))} | "
                       f"{ms(col('unseen', bin='Full route'))} | {ms(col('unseen_best'))} | "
                       f"{ms(col('unseen_antiloop'))} | {ms(contacts, scale=1, digits=2)} |")
    out.append("\n*Anti-loop = hand-written rule (not learned), reported separately.\n")

    # 2. By start distance, per family, test arteries pooled, per seed.
    curves = {}
    for fam in sorted({family(e) for e in exps}):
        pooled = defaultdict(lambda: defaultdict(list))
        for (e, s), d in runs.items():
            if family(e) == fam:
                for src, rows in d.items():
                    pooled[s][src] += rows
        out += [f"2. {fam}: success (%) by start distance (test arteries pooled)\n",
                "| Start | Seen | Unseen | Unseen + anti-loop* |", "|---|---|---|---|"]
        curve = {}
        for b in BINS:
            vals = {src: [rate(pooled[s].get(src, []), bin=b) for s in pooled]
                    for src in ("seen", "unseen", "unseen_antiloop")}
            curve[b] = vals
            out.append(f"| {b} | {ms(vals['seen'])} | {ms(vals['unseen'])} | {ms(vals['unseen_antiloop'])} |")
        out.append("\n*40 cm: capped at the route length when the route is shorter.\n")
        curves[fam] = (curve, len(pooled))

    # 3. Failures on the unseen artery.
    fails = [r for d in runs.values() for r in d["unseen"] if not r["success"]]
    wall = sum(r["contacts"] > 0.5 * r["steps"] for r in fails)
    loops = sum(r["oscillations"] > 0.5 * r["steps"] for r in fails)
    by_art = defaultdict(int)
    for r in fails:
        by_art[r["model_id"]] += 1
    out += ["3. Failures on the unseen artery (greedy DQN, last.pt)\n",
            f"- Total: {len(fails)} failures out of {sum(len(d['unseen']) for d in runs.values())} tasks",
            f"- Pushing against the wall (> 50 % of steps in contact): {wall}",
            f"- Back-and-forth (> 50 % of steps): {loops}",
            f"- Other (longer loops, too slow...): {len(fails) - wall - loops}",
            f"- By artery: {dict(sorted(by_art.items()))}\n"]

    text = "\n".join(out) + "\n"
    (root / "heldout_summary.txt").write_text(text, encoding="utf-8")
    with (root / "heldout_by_task.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["experiment", "seed", "source", "model_id", "target_node", "bin", "start_distance_mm",
                  "success", "steps", "contacts", "oscillations", "remaining_fraction"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for (exp, seed), d in sorted(runs.items()):
            for src, rows in d.items():
                for r in rows:
                    w.writerow({"experiment": exp, "seed": seed, "source": src, **r})
    print(text)
    for fam, (curve, n_seeds) in curves.items():
        plot(root, fam, curve, n_seeds)


def plot(root: Path, fam: str, curve: dict, n_seeds: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
    plt.rcParams.update({
        "font.size": 10, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(BINS))
    series = [("seen", "Seen arteries (training)", BLUE, "-"),
              ("unseen", "Unseen artery (held-out)", ORANGE, "-"),
              ("unseen_antiloop", "Unseen artery + anti-loop rule (hand-coded)", AQUA, "--")]
    for k, (src, label, color, ls) in enumerate(series):
        means, sds = [], []
        for b in BINS:
            v = [y for y in curve[b][src] if y is not None]
            means.append(100 * np.mean(v) if v else np.nan)
            sds.append(100 * np.std(v, ddof=1) if len(v) > 1 else 0.0)
        if np.all(np.isnan(means)):
            continue
        m, s = np.array(means), np.array(sds)
        yerr = [np.minimum(s, m), np.minimum(s, 100 - m)]   # error bars clipped to [0, 100]
        ax.errorbar(x + (k - 1) * 0.06, means, yerr=yerr, color=color, linestyle=ls, linewidth=2,
                    marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    capsize=3, label=label)
    ax.set_xticks(x, BINS)
    ax.set_xlabel("Start distance from target (along the vessel)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-2, 105)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=TEXT)
    fig.text(0.01, 0.01, f"{FAMILY_TITLE.get(fam, fam)}. Mean ± 1 SD over {n_seeds} seeds "
             "(held-out arteries pooled). * capped at route length.", color=TEXT2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(root / f"fig_{fam}_vs_distance.{ext}", **kw)
    plt.close(fig)
    print(f"Figure: {root / f'fig_{fam}_vs_distance.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    summarize(p.parse_args().root.resolve())
