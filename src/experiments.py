#!/usr/bin/env python3
"""Experiment definitions for train_dqn.py: launch runs in parallel, then aggregate.

All experiments share the same common settings (COMMON) and the same seeds,
hence the same validation / final-evaluation tasks: the only difference
between two experiments is their list of factors.

  # 1) run (resumable: finished runs are skipped)
  python experiments.py run --workers 8                                     # group 'main' = E0-E6
  python experiments.py run --experiments E0 E1 --seeds 0 --steps 20000      # quick test
  python experiments.py run --group long_routes --root ../results/long_routes
  python experiments.py run --group heldout --root ../results/heldout          # unseen aorta
  python experiments.py run --group generalization --root ../results/generalization

  # 2) summarize (table + validation curves in ../results/ablation/)
  python experiments.py summarize

Experiments are compared on final_eval (last checkpoint, on tasks never used
for checkpoint selection), mean +/- std over seeds.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# Processed arteries (0028/, 0029/, ...) produced by data/build_artery_maps.py.
DATA_ROOT = ROOT.parent / "data" / "processed"
RESULTS = ROOT.parent / "results"

COMMON = [
    "--data-root", str(DATA_ROOT),
    "--train-models", "0028", "0029", "0030",
    "--steps", "200000", "--warmup", "5000", "--eps-decay", "80000",
    "--buffer-size", "200000", "--gamma", "0.99",
    "--eval-every", "20000", "--val-per-model", "4", "--val-distances-mm", "4", "8",
    "--final-eval-per-model", "8", "--final-eval-distances-mm", "3", "6", "10",
    "--max-steps", "300", "--lidar-mode", "hybrid",
    "--max-ray-mm", "1.0", "--ray-step-mm", "0.1",
    "--n-actions", "8", "--threads", "1", "--print-every-episodes", "50",
]

OSC = ["--oscillation-penalty", "0.1"]

# Long routes: E5 factors (best of the ablation), with starts up to the full
# route. 'mixed' = 25 % full routes (inlet -> outlet) + 75 % starts drawn
# uniformly between 2 and the full route length. These options come after
# COMMON on the command line, so they override it.
LONG = [
    "--reward", "shaped", *OSC, "--memory", "--guidance",
    "--start-mode", "mixed", "--local-min-mm", "2", "--local-max-mm", "70",
    "--max-steps", "800",  # longest route: 64 units = at least 320 steps
    "--steps", "600000", "--eps-decay", "240000", "--warmup", "5000",
    "--eval-every", "50000",
    "--val-distances-mm", "5", "15", "30", "--val-full",
    "--final-eval-distances-mm", "3", "10", "20", "40", "--final-eval-full",
]
ARTERIES = ["0028", "0029", "0030"]
# Held-out test: every outlet (15 >= max), same distances as the final
# evaluation, plus full routes, with and without the anti-loop rule.
HELDOUT = ["--test-per-model", "15", "--test-distances-mm", "3", "10", "20", "40",
           "--test-full", "--antiloop"]
FULL = ["--reward", "shaped", *OSC, "--memory", "--guidance", "--augment", "--curriculum"]
ALL5 = ["0028", "0029", "0030", "0050", "0082"]
# E5-long settings + radius normalization, with lighter evaluations
# (4 training arteries, longer episodes in small vessels).
GEN = [
    *LONG, "--scale-mode", "radius",
    "--steps", "400000", "--eps-decay", "160000",
    "--val-per-model", "2", "--val-distances-mm", "5", "15", "--val-full",
    "--final-eval-per-model", "5", "--final-eval-distances-mm", "3", "10", "20", "--final-eval-full",
]

# (description, factors). E0-E3 = 2x2 factorial design (oscillation x memory),
# E4-E6 = cumulative additions, group 'loo' = Full minus one factor.
EXPERIMENTS = {
    "E0": ("Original DDQN (no DRIFT)", ["--reward", "original"]),
    "E1": ("+ oscillation penalty", ["--reward", "original", *OSC]),
    "E2": ("+ memory", ["--reward", "original", "--memory"]),
    "E3": ("oscillation + memory", ["--reward", "original", *OSC, "--memory"]),
    "E4": ("E3 + rescaled reward", ["--reward", "shaped", *OSC, "--memory"]),
    "E5": ("E4 + centerline guidance", ["--reward", "shaped", *OSC, "--memory", "--guidance"]),
    "E6": ("E5 + D4 augmentation + curriculum (Full)", FULL),
    # First version with the DRIFT action, to measure the effect of removing it.
    "REF": ("with DRIFT (9 actions)", ["--reward", "original", "--n-actions", "9"]),
    # Leave-one-factor-out from Full.
    "L-osc": ("Full without oscillation penalty",
              ["--reward", "shaped", "--memory", "--guidance", "--augment", "--curriculum"]),
    "L-mem": ("Full without memory",
              ["--reward", "shaped", *OSC, "--guidance", "--augment", "--curriculum"]),
    "L-guid": ("Full without guidance",
               ["--reward", "shaped", *OSC, "--memory", "--augment", "--curriculum"]),
    "L-shaped": ("Full with original reward",
                 ["--reward", "original", *OSC, "--memory", "--guidance", "--augment", "--curriculum"]),
    "L-aug": ("Full without augmentation or curriculum",
              ["--reward", "shaped", *OSC, "--memory", "--guidance"]),
    "E5-long": ("E5 on long routes (up to the full artery)", LONG),
    # Unseen artery (leave-one-artery-out): E5-long settings, trained on 2
    # arteries and tested once at the end on the 3rd (best.pt, selected on the
    # training arteries' validation). The final evaluation (last.pt) stays on
    # the training arteries -> seen vs unseen comparison.
    **{f"HO-{test}": (f"E5-long, tested on unseen {test}", [
        *LONG, "--train-models", *[m for m in ARTERIES if m != test],
        "--test-models", test, *HELDOUT]) for test in ARTERIES},
    # Generalization across anatomies (aortas 0028-0030, cerebral 0050, pulmonary 0082),
    # with the radius-normalized simulator (--scale-mode radius).
    # L5-<m>: leave-one-out over the 5 arteries (train on 4, test on <m>).
    **{f"L5-{test}": (f"Radius-normalized, 5 arteries, tested on unseen {test}", [
        *GEN, "--train-models", *[m for m in ALL5 if m != test],
        "--test-models", test, *HELDOUT, "--test-checkpoints", "last"]) for test in ALL5},
    # RZ: "normalization only" control: same 3 training aortas as E5-long, tested
    # on 0050 and 0082. Compared with the zero-shot test of E5-long (absolute units).
    "RZ": ("Radius-normalized, 3 aortas, tested on 0050 + 0082", [
        *GEN, "--train-models", *ARTERIES, "--test-models", "0050", "0082",
        *HELDOUT, "--test-checkpoints", "last"]),
}
GROUPS = {
    "main": ["E0", "E1", "E2", "E3", "E4", "E5", "E6"],
    "factorial": ["E0", "E1", "E2", "E3"],
    "loo": ["E6", "L-osc", "L-mem", "L-guid", "L-shaped"],
    "long_routes": ["E5-long"],
    "heldout": [f"HO-{m}" for m in ARTERIES],
    "loo5": [f"L5-{m}" for m in ALL5],
    "rz": ["RZ"],
    "generalization": ["RZ", *[f"L5-{m}" for m in ALL5]],
    "all": list(EXPERIMENTS),
}

# Fixed categorical color per experiment.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLOR = {e: SERIES[i] for i, e in enumerate(["E0", "E1", "E2", "E3", "E4", "E5", "E6", "REF"])}
COLOR["E5-long"] = COLOR["E5"]


def run_dir(root: Path, exp: str, seed: int) -> Path:
    return root / exp / f"seed{seed}"


def is_done(path: Path) -> bool:
    """A run is finished when its final evaluation, and its held-out test if any, are written."""
    if not (path / "final_eval_metrics.json").is_file():
        return False
    try:
        settings = json.loads((path / "run_settings.json").read_text(encoding="utf-8"))
        has_test = bool(settings["args"].get("test_models"))
    except (OSError, KeyError, ValueError):
        has_test = False
    return not has_test or any((path / f).is_file() for f in
                               ("heldout_test_metrics.json", "heldout_test_last_metrics.json"))


def launch(args):
    root = Path(args.root).resolve()
    exps = args.experiments or GROUPS[args.group]
    unknown = [e for e in exps if e not in EXPERIMENTS]
    if unknown:
        sys.exit(f"Unknown experiments: {unknown}. Available: {list(EXPERIMENTS)}")
    # Seed-major order: every experiment gets seed 0 before any gets seed 1,
    # so that partial results stay comparable.
    jobs = [(e, s) for s in args.seeds for e in exps]
    todo = [(e, s) for e, s in jobs if not is_done(run_dir(root, e, s))]
    n_done = len(jobs) - len(todo)
    if args.eval_only:
        # Evaluation only: just the runs whose training finished (last.pt exists).
        missing = [(e, s) for e, s in todo if not (run_dir(root, e, s) / "last.pt").is_file()]
        for e, s in missing:
            print(f"  {e} seed{s}: no last.pt, skipped (retrain without --eval-only)", flush=True)
        todo = [j for j in todo if j not in missing]
    print(f"{len(jobs)} runs planned, {n_done} already finished, {len(todo)} to run "
          f"({args.workers} in parallel).", flush=True)

    def command(exp: str, seed: int) -> list[str]:
        cmd = [sys.executable, str(ROOT / "train_dqn.py"), *COMMON, *EXPERIMENTS[exp][1],
               "--seed", str(seed), "--out", str(run_dir(root, exp, seed))]
        if args.steps:
            cmd += ["--steps", str(args.steps), "--eps-decay", str(int(0.4 * args.steps)),
                    "--eval-every", str(max(1000, args.steps // 10)),
                    "--warmup", str(min(5000, args.steps // 10))]
        if args.lidar_mode:
            cmd += ["--lidar-mode", args.lidar_mode]
        if args.eval_only:
            cmd += ["--eval-only"]
        return cmd

    if args.dry_run:
        for e, s in todo:
            print(" ".join(command(e, s)))
        return

    root.mkdir(parents=True, exist_ok=True)
    (root / "ablation_plan.json").write_text(json.dumps({
        "common": COMMON, "experiments": {e: EXPERIMENTS[e] for e in exps},
        "seeds": args.seeds, "steps_override": args.steps}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    def work(exp: str, seed: int):
        out = run_dir(root, exp, seed)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        log_name = "eval.log" if args.eval_only else "train.log"  # keep the training log
        with (out / log_name).open("w", encoding="utf-8") as log:
            code = subprocess.call(command(exp, seed), stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        return exp, seed, code, time.monotonic() - t0

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, e, s) for e, s in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            exp, seed, code, dt = fut.result()
            status = "OK" if code == 0 else f"FAILED (code {code}, see {'eval' if args.eval_only else 'train'}.log)"
            failures += code != 0
            print(f"[{k}/{len(todo)}] {exp} seed{seed}: {status} in {dt/60:.1f} min", flush=True)
    print(f"Done. Failures: {failures}. Next: python experiments.py summarize --root {root}", flush=True)


# ----------------------------------------------------------------------------- summary

METRICS = [("success_rate", "Success", 100.0), ("mean_remaining_fraction", "Remaining dist.", 1.0),
           ("contacts_per_100_steps", "Contacts/100", 1.0),
           ("oscillations_per_100_steps", "Oscill./100", 1.0), ("mean_steps_success", "Steps (success)", 1.0)]


def load_runs(root: Path) -> dict:
    """{exp: {seed: {'final': metrics, 'val': [(step, success)], 'val_last3': float}}}"""
    import csv
    data = {}
    for exp in EXPERIMENTS:
        for seed_dir in sorted((root / exp).glob("seed*")) if (root / exp).is_dir() else []:
            if not is_done(seed_dir):
                continue
            seed = int(seed_dir.name[4:])
            final = json.loads((seed_dir / "final_eval_metrics.json").read_text(encoding="utf-8"))
            with (seed_dir / "validation_history.csv").open(encoding="utf-8") as f:
                val = [(int(r["step"]), float(r["success_rate"]))
                       for r in csv.DictReader(f) if r["model_id"] == "overall"]
            data.setdefault(exp, {})[seed] = dict(
                final=final, val=val, val_last3=float(np.mean([v for _, v in val[-3:]])))
    return data


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)


def fmt(m, s, scale=1.0, digits=1):
    if m is None:
        return "—"
    return f"{m*scale:.{digits}f} ± {s*scale:.{digits}f}"


def paired_delta(data, a: str, b: str):
    """Final success difference b - a, paired by seed (same tasks)."""
    seeds = sorted(set(data.get(a, {})) & set(data.get(b, {})))
    d = [data[b][s]["final"]["success_rate"] - data[a][s]["final"]["success_rate"] for s in seeds]
    return mean_std(d) + (len(seeds),)


def summarize(args):
    root = Path(args.root).resolve()
    data = load_runs(root)
    if not data:
        sys.exit(f"No finished run in {root}")
    rows, lines = [], []
    lines.append(f"Ablation summary: {root.name}\n")
    lines.append("Final evaluation of the last checkpoint (mean +/- std over seeds).\n")
    header = ["Exp", "Description", "n"] + [name for _, name, _ in METRICS] + ["Val. success (last 3)"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for exp in EXPERIMENTS:
        if exp not in data:
            continue
        runs = data[exp]
        row = {"experiment": exp, "description": EXPERIMENTS[exp][0], "n_seeds": len(runs)}
        cells = [exp, EXPERIMENTS[exp][0], str(len(runs))]
        for key, name, scale in METRICS:
            m, s = mean_std([r["final"][key] for r in runs.values()])
            row[f"{key}_mean"], row[f"{key}_std"] = m, s
            cells.append(fmt(m, s, scale, 0 if key == "mean_steps_success" else (1 if scale == 100 else 2)))
        m, s = mean_std([r["val_last3"] for r in runs.values()])
        row["val_last3_success_mean"], row["val_last3_success_std"] = m, s
        cells.append(fmt(m, s, 100))
        rows.append(row)
        lines.append("| " + " | ".join(cells) + " |")

    # 2x2 factorial design: main effects and interaction (on final success).
    if all(e in data for e in ("E0", "E1", "E2", "E3")):
        sr = {e: np.mean([r["final"]["success_rate"] for r in data[e].values()]) for e in ("E0", "E1", "E2", "E3")}
        lines.append("\n2x2 factorial design (final success, percentage points)\n")
        lines.append(f"- Main effect of oscillation penalty: {100*((sr['E1']+sr['E3'])-(sr['E0']+sr['E2']))/2:+.1f}")
        lines.append(f"- Main effect of memory: {100*((sr['E2']+sr['E3'])-(sr['E0']+sr['E1']))/2:+.1f}")
        lines.append(f"- Interaction: {100*((sr['E3']-sr['E2'])-(sr['E1']-sr['E0'])):+.1f} "
                     "(> 0: the two reinforce each other)")

    lines.append("\nPaired comparisons by seed (delta final success, percentage points)\n")
    pairs = [("E0", "E1"), ("E0", "E2"), ("E0", "E3"), ("E3", "E4"), ("E4", "E5"), ("E5", "E6"),
             ("REF", "E0"), ("L-osc", "E6"), ("L-mem", "E6"), ("L-guid", "E6"),
             ("L-shaped", "E6"), ("L-aug", "E6")]
    for a, b in pairs:
        m, s, n = paired_delta(data, a, b)
        if n:
            lines.append(f"- {b} vs {a} ({EXPERIMENTS[b][0]} / {EXPERIMENTS[a][0]}): "
                         f"{100*m:+.1f} ± {100*s:.1f} (n={n})")
    lines.append("\nWith 3 seeds, a difference smaller than about 2 standard deviations is not conclusive.")

    text = "\n".join(lines) + "\n"
    (root / "ablation_summary.txt").write_text(text, encoding="utf-8")
    import csv
    with (root / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(text)
    plot(root, data)


def plot(root: Path, data: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    })

    # Validation curves: small multiples (factorial | cumulative), fixed color per experiment.
    # The final-success bar chart is produced by analysis/plot_ablation.py.
    panels = [("Factorial design: oscillation x memory", ["E0", "E1", "E2", "E3"]),
              ("Cumulative additions", ["E3", "E4", "E5", "E6"])]
    panels = [(t, [e for e in exps if e in data]) for t, exps in panels]
    panels = [(t, exps) for t, exps in panels if exps]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.2), sharey=True, squeeze=False)
        for ax, (title, exps) in zip(axes[0], panels):
            for exp in exps:
                curves = [dict(r["val"]) for r in data[exp].values()]
                steps = sorted(set.intersection(*(set(c) for c in curves)))
                if not steps:
                    continue
                y = np.array([[c[s] for s in steps] for c in curves]) * 100
                x = np.array(steps) / 1000
                ax.fill_between(x, y.min(0), y.max(0), color=COLOR[exp], alpha=0.12, linewidth=0)
                ax.plot(x, y.mean(0), color=COLOR[exp], linewidth=2,
                        label=f"{exp} — {EXPERIMENTS[exp][0]} (n={len(curves)})")
            ax.set_title(title, color=TEXT, loc="left", fontsize=11)
            ax.set_xlabel("Training steps (thousands)")
            ax.set_ylim(-2, 102)
            ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT2)
        axes[0][0].set_ylabel("Validation success (%)")
        fig.text(0.01, 0.01, "Line: mean over seeds. Band: min-max over seeds.",
                 color=TEXT2, fontsize=8)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(root / "ablation_validation_curves.png", dpi=170)
        plt.close(fig)
        print(f"Figure: {root/'ablation_validation_curves.png'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--group", choices=sorted(GROUPS), default="main")
    r.add_argument("--experiments", nargs="+", help="Overrides --group")
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--steps", type=int, default=0, help="Overrides the step budget (quick tests)")
    r.add_argument("--lidar-mode", choices=["hybrid", "topology", "edge"], default=None,
                   help="Overrides the lidar mode (edge: ~10x faster, conservative rays at junctions)")
    r.add_argument("--eval-only", action="store_true",
                   help="Do not retrain: reload last.pt/best.pt and redo the final evaluation "
                        "and held-out test (log in eval.log)")
    r.add_argument("--root", default=str(RESULTS / "ablation"))
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--root", default=str(RESULTS / "ablation"))
    a = p.parse_args()
    launch(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
