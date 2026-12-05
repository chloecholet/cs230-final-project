#!/usr/bin/env python3
"""Analysis of the E5-long experiment (training up to full routes).

From src/:
    python analysis/analyze_long_routes.py            # everything (~15 min the first time)
    python analysis/analyze_long_routes.py --report   # report only (cached evaluations)

Steps:
  1. Evaluate the last.pt checkpoints of E5 (trained on short starts) and E5-long,
     3 seeds, on EXACTLY the 120 final-evaluation tasks of E5-long (same starts,
     base_seed 20000), with 3 action-selection methods:
       - greedy   : best action by Q-value (= DQN alone, main result)
       - eps05    : 5 % random actions (diagnostic test)
       - antiloop : train_dqn.AntiLoopPolicy (hand-written rule, not learned)
  2. Run the reference centerline controller (knows the graph) on every full
     route, to compare the number of steps.
  3. Write ../results/long_routes/analysis/long_routes_report.txt and print it.

Evaluations are cached as CSV files: delete them to recompute.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
RESULTS = SRC.parent / "results"
sys.path.insert(0, str(SRC))

CHECKPOINTS = {"E5": RESULTS / "ablation" / "E5", "E5-long": RESULTS / "long_routes" / "E5-long"}
JOBS = [("E5", "greedy"), ("E5", "antiloop"),
        ("E5-long", "greedy"), ("E5-long", "eps05"), ("E5-long", "antiloop")]
METHOD_NAMES = {"greedy": "DQN (greedy)", "eps05": "5 % random actions", "antiloop": "DQN + anti-loop"}


# ----------------------------------------------------------------------------- step 1

def make_eval_env(seed: int):
    """Environment and tasks identical to the final evaluation of E5-long."""
    import train_dqn as D
    import experiments as R
    args = D.parse_args([*R.COMMON, *R.EXPERIMENTS["E5-long"][1], "--seed", str(seed), "--out", "x"])
    env = D.make_env(args.train_models, args)
    env.local_distance_mm = (args.local_min_mm, args.local_max_mm)  # same as validation_env in train()
    tasks = D.build_fixed_tasks(env, args.final_eval_per_model, args.final_eval_distances_mm,
                                include_full=True)
    labels = [f"{d:g} cm" for d in args.final_eval_distances_mm] + ["full"]
    return env, tasks, labels


def evaluate_one(exp: str, seed: int, method: str, out_csv: Path):
    """Run in a subprocess (one core per evaluation)."""
    import torch
    import train_dqn as D
    torch.set_num_threads(1)
    device = torch.device("cpu")
    env, tasks, _ = make_eval_env(seed)
    ck = torch.load(CHECKPOINTS[exp] / f"seed{seed}" / "last.pt", map_location="cpu", weights_only=True)
    q = D.QNetwork(ck["n_features"], ck["n_actions"], ck["hidden"])
    q.load_state_dict(ck["model_state_dict"])
    if method == "greedy":
        policy = lambda o: D.greedy_action(q, o, device)
    elif method == "eps05":
        rng = np.random.default_rng(seed + 555)
        policy = lambda o: (int(rng.integers(ck["n_actions"])) if rng.random() < 0.05
                            else D.greedy_action(q, o, device))
    elif method == "antiloop":
        policy = D.AntiLoopPolicy(q, env, device, cell_mm=0.1)
    else:
        raise ValueError(method)
    metrics, rows = D.evaluate_fixed(env, policy, tasks, base_seed=20000)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    D.write_csv(out_csv, rows)
    extra = f" | overrides={policy.n_overrides}" if method == "antiloop" else ""
    print(f"{exp:8s} seed{seed} {method:9s}: success {metrics['success_rate']:.1%}{extra}", flush=True)


def run_evaluations(out: Path, seeds: list[int], workers: int):
    todo = [(e, s, m) for e, m in JOBS for s in seeds
            if not (out / f"eval_{e}_{m}_seed{s}.csv").is_file()]
    if not todo:
        print("Evaluations: all cached.")
        return
    print(f"Evaluations: {len(todo)} to run ({workers} in parallel)...", flush=True)

    def work(job):
        e, s, m = job
        cmd = [sys.executable, str(Path(__file__).resolve()), "--_one", e, str(s), m,
               str(out / f"eval_{e}_{m}_seed{s}.csv")]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=SRC)
        print(res.stdout.strip() or res.stderr.strip()[-500:], flush=True)
        return res.returncode

    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(work, todo))
    if any(codes):
        sys.exit("At least one evaluation failed (see above).")


# ----------------------------------------------------------------------------- step 2

def run_reference(out: Path) -> Path:
    path = out / "reference_controller.csv"
    if not path.is_file():
        print("Reference controller on the 3 arteries...", flush=True)
        import experiments as R
        folders = [str(R.DATA_ROOT / m) for m in ("0028", "0029", "0030")]
        subprocess.run([sys.executable, str(SRC / "simulator" / "centerline_controller.py"),
                        *folders, "--max-steps", "800", "--csv", str(path)], check=True, cwd=SRC)
    return path


# ----------------------------------------------------------------------------- step 3

def load(out: Path, exp: str, method: str, seeds: list[int], labels: list[str]) -> dict:
    data = {}
    for s in seeds:
        rows = list(csv.DictReader(open(out / f"eval_{exp}_{method}_seed{s}.csv", encoding="utf-8")))
        for i, r in enumerate(rows):           # build_fixed_tasks: distances then 'full', per outlet
            r["req"] = labels[i % len(labels)]
            for k in ("success", "steps", "contacts", "oscillations"):
                r[k] = int(r[k])
        data[s] = rows
    return data


def ms(values, digits=1):
    v = np.asarray(values, dtype=float)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{digits}f} ± {sd:.{digits}f}"


def success_by(data, seeds, pred):
    return [100 * np.mean([r["success"] for r in data[s] if pred(r)]) for s in seeds]


def failure_type(r) -> str:
    if r["contacts"] >= 0.5 * r["steps"]:
        return "pushes against the wall"
    if r["oscillations"] >= 0.5 * r["steps"]:
        return "back-and-forth"
    return "longer loop / other"


def report(out: Path, seeds: list[int]) -> str:
    env, _, labels = make_eval_env(seeds[0])
    D = {(e, m): load(out, e, m, seeds, labels) for e, m in JOBS}
    g_short, g_long = D[("E5", "greedy")], D[("E5-long", "greedy")]
    L = ["E5-long analysis\n",
         f"last.pt evaluated on the {len(g_long[seeds[0]])} final tasks of E5-long, "
         f"seeds {seeds}, mean ± std over seeds. Same 3 arteries as in training.\n"]

    # 1. Success by start distance
    L += ["1. Success (%) by requested start distance (greedy DQN)\n",
          "| Start | E5 (trained short) | E5-long | Mean actual distance (cm) |", "|---|---|---|---|"]
    for k in labels:
        dist = np.mean([float(r["initial_graph_distance_3d_mm"]) for r in g_long[seeds[0]] if r["req"] == k])
        L.append(f"| {k} | {ms(success_by(g_short, seeds, lambda r: r['req'] == k))} | "
                 f"{ms(success_by(g_long, seeds, lambda r: r['req'] == k))} | {dist:.1f} |")
    L.append(f"| Total | {ms(success_by(g_short, seeds, lambda r: True))} | "
             f"{ms(success_by(g_long, seeds, lambda r: True))} | |")
    L.append("\nRequested distance > route length -> capped at the route length.\n")

    # 2. Quality of successful episodes
    L += ["2. Successful E5-long episodes (greedy DQN)\n",
          "| Start | Mean steps | Contacts / 100 steps | Back-and-forth / 100 steps |", "|---|---|---|---|"]
    for k in labels:
        R = [r for s in seeds for r in g_long[s] if r["req"] == k and r["success"]]
        st = sum(r["steps"] for r in R)
        L.append(f"| {k} | {np.mean([r['steps'] for r in R]):.1f} | "
                 f"{100 * sum(r['contacts'] for r in R) / st:.2f} | "
                 f"{100 * sum(r['oscillations'] for r in R) / st:.2f} |")

    ref = {(r["model_id"], r["target_node"]): r
           for r in csv.DictReader(open(run_reference(out), encoding="utf-8"))}
    ratios = [r["steps"] / int(ref[(r["model_id"], r["target_node"])]["steps"])
              for s in seeds for r in g_long[s]
              if r["req"] == "full" and r["success"]
              and ref[(r["model_id"], r["target_node"])]["reached"] == "True"]
    ref_ok = sum(r["reached"] == "True" for r in ref.values())
    L.append(f"\nReference controller: {ref_ok}/{len(ref)} outlets reached from the inlet. "
             f"Full routes solved by both (n={len(ratios)}): DQN steps / reference steps = "
             f"median {np.median(ratios):.2f} (min {min(ratios):.2f}, max {max(ratios):.2f}).")
    missed = [f"{k[0]}/{k[1]}" for k, r in ref.items() if r["reached"] != "True"]
    if missed:
        L.append(f"Outlets missed by the reference: {', '.join(missed)}.")
    L.append("2D path length / 3D distance is not a valid efficiency metric (the 2D projection shortens paths).\n")

    # 3. Failures
    fails = [(s, r) for s in seeds for r in g_long[s] if not r["success"]]
    L += [f"3. The {len(fails)} failures of E5-long (greedy DQN)\n",
          f"Failures stopped by the {env.max_steps}-step limit: "
          f"{sum(r['steps'] >= env.max_steps for _, r in fails)}/{len(fails)}.\n",
          "| Type | Count |", "|---|---|"]
    types = {}
    for _, r in fails:
        types[failure_type(r)] = types.get(failure_type(r), 0) + 1
    L += [f"| {t} | {n} |" for t, n in sorted(types.items(), key=lambda x: -x[1])]
    by_art = {}
    for _, r in fails:
        by_art[r["model_id"]] = by_art.get(r["model_id"], 0) + 1
    L.append("\nBy artery: " + ", ".join(f"{a} = {n}" for a, n in sorted(by_art.items())) + "\n")
    L += ["| Seed | Artery | Outlet | Start | Remaining fraction | Contacts | Back-and-forth | Type |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {s} | {r['model_id']} | {r['target_node']} | {r['req']} | {float(r['remaining_fraction']):.2f} | "
          f"{r['contacts']} | {r['oscillations']} | {failure_type(r)} |" for s, r in fails]

    # 4. Action-selection methods
    L += ["\n4. Breaking loops (E5-long, same tasks)\n",
          "| Method | Success (%) | Contacts / 100 steps (successes) | Back-and-forth / 100 steps (successes) | Mean steps (full route, successes) |",
          "|---|---|---|---|---|"]
    for m in ("greedy", "eps05", "antiloop"):
        d = D[("E5-long", m)]
        R = [r for s in seeds for r in d[s] if r["success"]]
        st = sum(r["steps"] for r in R)
        L.append(f"| {METHOD_NAMES[m]} | {ms(success_by(d, seeds, lambda r: True))} | "
                 f"{100 * sum(r['contacts'] for r in R) / st:.2f} | "
                 f"{100 * sum(r['oscillations'] for r in R) / st:.2f} | "
                 f"{np.mean([r['steps'] for r in R if r['req'] == 'full']):.1f} |")
    al, gl = D[("E5-long", "antiloop")], g_long
    same = sum(a["steps"] == g["steps"] for s in seeds for g, a in zip(gl[s], al[s]) if g["success"])
    n_ok = sum(g["success"] for s in seeds for g in gl[s])
    L.append(f"\nEpisodes already solved by the greedy DQN and unchanged with the anti-loop rule: {same}/{n_ok}.")
    L.append(f"Control: E5 (trained short) + anti-loop = "
             f"{ms(success_by(D[('E5', 'antiloop')], seeds, lambda r: True))} % "
             f"(vs {ms(success_by(g_short, seeds, lambda r: True))} % without): "
             "the rule does not replace training.")
    L.append("\nThe anti-loop rule is hand-written: it is reported separately from the greedy DQN.\n")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=str(RESULTS / "long_routes" / "analysis"))
    p.add_argument("--report", action="store_true", help="Report only (cached evaluations)")
    p.add_argument("--_one", nargs=4, help=argparse.SUPPRESS)  # internal: exp seed method csv
    a = p.parse_args()
    if a._one:
        exp, seed, method, csv_path = a._one
        evaluate_one(exp, int(seed), method, Path(csv_path))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.report:
        run_evaluations(out, a.seeds, a.workers)
    text = report(out, a.seeds)
    (out / "long_routes_report.txt").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\nReport written to {out / 'long_routes_report.txt'}")


if __name__ == "__main__":
    main()
