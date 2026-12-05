#!/usr/bin/env python3
"""Zero-shot test (no retraining) on new anatomies (0050 cerebral, 0082 pulmonary).

Evaluates existing checkpoints (by default the 3 seeds of E5-long, trained on the
3 aortas) as they are on other arteries, with EXACTLY the checkpoint's environment
settings (read from the .pt file), greedily and with the anti-loop rule. Tasks are
the same as in the held-out test of train_dqn.py (at most 15 outlets per artery,
starts 3/10/20/40 + full route, base_seed 30000), so the results compare directly
with the RZ group (same training, radius-normalized simulator).

From src/:
    python analysis/eval_zero_shot.py run --workers 12        # ~1 h (0082 is slow)
    python analysis/eval_zero_shot.py summarize                # table + figure
    python analysis/eval_zero_shot.py run --checkpoints "../results/heldout/HO-*/seed*/last.pt"

Outputs: ../results/zeroshot/<checkpoint>/<artery>_<policy>_tasks.csv,
zeroshot_summary.txt, fig_zeroshot.png/.pdf
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
PROJECT = SRC.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))

DATA = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"
DEFAULT_CKPTS = str(RESULTS / "long_routes" / "E5-long" / "seed*" / "last.pt")
DEFAULT_OUT = RESULTS / "zeroshot"
POLICIES = ("greedy", "antiloop")


def label_of(ckpt: Path) -> str:
    """results/long_routes/E5-long/seed0/last.pt -> E5-long_seed0_last"""
    return f"{ckpt.parent.parent.name}_{ckpt.parent.name}_{ckpt.stem}"


def one_job(ckpt: str, model: str, policy: str, per_model: int, distances: list[float],
            full: bool, out: str, lidar_mode: str | None) -> dict:
    import torch
    from train_dqn import AntiLoopPolicy, QNetwork, build_fixed_tasks, evaluate_fixed, greedy_action, write_csv
    from simulator.vessel_env import VMRVesselEnv

    torch.set_num_threads(1)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    settings = dict(ck["environment_settings"])
    if lidar_mode:
        settings["lidar_mode"] = lidar_mode
    env = VMRVesselEnv([DATA / model], seed=0, **settings)
    q = QNetwork(ck["n_features"], ck["n_actions"], ck["hidden"])
    q.load_state_dict(ck["model_state_dict"])
    q.eval()
    if env.n_features != ck["n_features"]:
        raise ValueError(f"{ckpt}: observation {env.n_features} != network {ck['n_features']}")
    device = torch.device("cpu")
    tasks = build_fixed_tasks(env, per_model, distances, include_full=full)
    pol = (AntiLoopPolicy(q, env, device, 0.1) if policy == "antiloop"
           else (lambda obs: greedy_action(q, obs, device)))
    t0 = time.monotonic()
    metrics, rows = evaluate_fixed(env, pol, tasks, base_seed=30000)
    folder = Path(out) / label_of(Path(ckpt))
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / f"{model}_{policy}_tasks.csv", rows)
    metrics.update(checkpoint=ckpt, model=model, policy=policy,
                   scale_mode=settings.get("scale_mode", "absolute"),
                   lidar_mode=settings["lidar_mode"], minutes=(time.monotonic() - t0) / 60)
    (folder / f"{model}_{policy}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run(args):
    ckpts = sorted(glob.glob(args.checkpoints))
    if not ckpts:
        sys.exit(f"No checkpoint matches {args.checkpoints}")
    jobs = [(c, m, p) for c in ckpts for m in args.models for p in args.policies]
    print(f"{len(ckpts)} checkpoints x {len(args.models)} arteries x {len(args.policies)} policies "
          f"= {len(jobs)} evaluations ({args.workers} in parallel)", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one_job, c, m, p, args.per_model, args.distances, not args.no_full,
                          str(args.out), args.lidar_mode): (c, m, p) for c, m, p in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            c, m, p = futs[fut]
            try:
                r = fut.result()
                print(f"[{k}/{len(jobs)}] {label_of(Path(c))} {m} {p}: success={r['success_rate']:.1%} "
                      f"(n={r['n_tasks']}, {r['minutes']:.0f} min)", flush=True)
            except Exception as exc:  # one failure must not stop the others
                print(f"[{k}/{len(jobs)}] {label_of(Path(c))} {m} {p}: FAILED {exc!r}", flush=True)
    summarize(args)


def summarize(args):
    from summarize_heldout import BINS, ms, per_100, rate, read_tasks
    out = Path(args.out)
    groups = defaultdict(list)    # (source, artery, policy) -> [rows per seed]
    for f in sorted(out.glob("*/*_tasks.csv")):
        model, policy = f.stem.replace("_tasks", "").split("_", 1)
        source = f.parent.name.rsplit("_seed", 1)[0]
        groups[(source, model, policy)].append(read_tasks(f))
    # RZ group (radius-normalized, same tasks), if it has already been run.
    for seed_dir in sorted((Path(args.rz_root) / "RZ").glob("seed*")):
        for policy, name in (("greedy", "heldout_test_last_tasks.csv"),
                             ("antiloop", "heldout_test_last_antiloop_tasks.csv")):
            if (seed_dir / name).is_file():
                rows = read_tasks(seed_dir / name)
                for model in sorted({r["model_id"] for r in rows}):
                    groups[("RZ (radius-normalised)", model, policy)].append(
                        [r for r in rows if r["model_id"] == model])
    if not groups:
        sys.exit(f"Nothing to summarize in {out}")

    ref = {}
    for policy, name in (("greedy", "centerline_greedy.csv"), ("antiloop", "centerline_antiloop.csv")):
        path = RESULTS / "centerline_baseline" / name
        if path.is_file():
            with path.open(encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    m = f"{int(r['model_id']):04d}"
                    ok, n = ref.get((m, policy), (0, 0))
                    ref[(m, policy)] = (ok + (r["reached"] in ("True", "1")), n + 1)

    lines = [f"Zero-shot test on new anatomies: {out.name}\n",
             "Mean ± std over seeds. Same tasks for every source "
             "(at most 15 outlets, starts 3/10/20/40 cm + full route). "
             "Anti-loop = hand-written rule, reported separately.\n",
             "| Source | Artery | Policy | n seeds | Success (%) | " + " | ".join(BINS) +
             " | Contacts/100 (successes) | Reference controller (full route) |",
             "|---|---|---|---|---|" + "---|" * len(BINS) + "---|---|"]
    for (source, model, policy), per_seed in sorted(groups.items()):
        total = [rate(rows) for rows in per_seed]
        by_bin = [ms([rate(rows, bin=b) for rows in per_seed]) for b in BINS]
        contacts = [per_100(rows, "contacts") for rows in per_seed]
        ok, n = ref.get((model, policy), (None, None))
        lines.append(f"| {source} | {model} | {policy} | {len(per_seed)} | {ms(total)} | "
                     + " | ".join(by_bin) + f" | {ms(contacts, scale=1, digits=2)} | "
                     + (f"{ok}/{n}" if n else "—") + " |")
    text = "\n".join(lines) + "\n"
    (out / "zeroshot_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    plot(out, groups)


def plot(out: Path, groups: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from summarize_heldout import rate
    BLUE, ORANGE = "#2a78d6", "#eb6834"
    TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
    plt.rcParams.update({
        "font.size": 10, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    sources = sorted({s for s, _, p in groups if p == "greedy"})
    models = sorted({m for _, m, p in groups if p == "greedy"})
    colors = {s: (ORANGE if s.startswith("RZ") else BLUE) for s in sources}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    width = 0.8 / max(1, len(sources))
    for i, s in enumerate(sources):
        for j, m in enumerate(models):
            per_seed = groups.get((s, m, "greedy"))
            if not per_seed:
                continue
            vals = np.array([rate(rows) for rows in per_seed]) * 100
            xpos = j + (i - (len(sources) - 1) / 2) * width
            ax.bar(xpos, vals.mean(), width=width * 0.9, color=colors[s], edgecolor=SURFACE, linewidth=2,
                   label=s if j == 0 else None, zorder=2)
            ax.scatter(np.full(len(vals), xpos), vals, s=26, color=TEXT, edgecolor=SURFACE, zorder=3)
            ax.text(xpos, max(vals.mean(), vals.max()) + 2.5, f"{vals.mean():.0f}%", ha="center",
                    va="bottom", fontsize=8.5, color=TEXT)
    names = {"0050": "0050 (cerebral)", "0082": "0082 (pulmonary)"}
    ax.set_xticks(range(len(models)), [names.get(m, m) for m in models])
    ax.set_ylabel("Success rate on unseen anatomy (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=TEXT)
    fig.text(0.01, 0.01, "Trained on 3 abdominal aortas only, greedy policy. Bars = mean, dots = seeds.",
             color=TEXT2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(out / f"fig_zeroshot.{ext}", **kw)
    plt.close(fig)
    print(f"Figure: {out / 'fig_zeroshot.png'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoints", default=DEFAULT_CKPTS, help="glob of the .pt files to evaluate")
    r.add_argument("--models", nargs="+", default=["0050", "0082"])
    r.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    r.add_argument("--per-model", type=int, default=15)
    r.add_argument("--distances", nargs="+", type=float, default=[3.0, 10.0, 20.0, 40.0])
    r.add_argument("--no-full", action="store_true", help="Skip full routes")
    r.add_argument("--lidar-mode", choices=["hybrid", "topology", "edge"], default=None,
                   help="Default: the checkpoint's lidar mode")
    r.add_argument("--workers", type=int, default=12)
    for sp in (r, sub.add_parser("summarize")):
        sp.add_argument("--out", type=Path, default=DEFAULT_OUT)
        sp.add_argument("--rz-root", type=Path, default=RESULTS / "generalization",
                        help="Folder containing RZ/ (comparison with the radius-normalized simulator)")
    a = p.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
