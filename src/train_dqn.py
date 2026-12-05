"""Double DQN agent for VMRVesselEnv (training, validation, final evaluation, held-out test).

Network: MLP n_features -> 128 -> 128 -> n_actions (ReLU, He init), Huber loss,
Adam, experience replay, soft-updated target network, epsilon-greedy exploration.
Every design choice studied in the ablation is a command-line flag, so that
experiments.py can switch them on one at a time:

  --n-actions 8|9             8 = no DRIFT action (default), 9 = with DRIFT
  --reward original|shaped    original: time 0.01, wall 0.5, goal 10
                              shaped  : time 0.02, wall 0.1, goal 20,
                                        + best-progress bonus (0.5)
  --oscillation-penalty X     penalty when the robot moves back onto its t-2 position
  --memory                    +2 features: last actual displacement
  --guidance                  +4 features: guidance along the centerline path
  --augment                   data augmentation with the 8 symmetries of the square (D4)
  --curriculum                start distance grows with the success rate
  --antiloop                  also run final evaluation / test with the hand-written
                              anti-loop rule (not learned; reported separately)
  --scale-mode radius         express lengths in units of the local vessel radius
  --eval-only                 re-evaluate an existing run without training

Examples (from src/):
  python train_dqn.py --train-models 0028 0029 --steps 3000 --out ../results/smoke_test
  python train_dqn.py --train-models 0028 0029 --test-models 0030 --steps 300000 \\
      --reward shaped --oscillation-penalty 0.1 --memory --guidance --out ../results/my_run

Validation uses fixed scenarios on the TRAINING arteries; it does not measure
generalization. Use --test-models (arteries excluded from training) for that.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from simulator.vessel_env import DIRECTIONS, VMRVesselEnv


CONFIG = dict(
    total_steps=80_000, gamma=0.99, lr=3e-4, batch_size=64,
    buffer_size=50_000, warmup_steps=2_000,
    eps_start=1.0, eps_end=0.10, eps_decay_steps=60_000,
    tau=0.005, grad_clip=10.0, hidden=128,
    eval_every_steps=5_000, seed=0,
)

# Reward presets. With a step of 0.2 units, a perfect step earns +0.2 of progress.
# With 'original', one wall contact (-0.5) costs 2.5 steps of progress, which
# pushes the agent to stay still or oscillate; 'shaped' makes moving forward worth the risk.
REWARD_PRESETS = {
    "original": dict(time_penalty=0.01, wall_penalty=0.5, goal_bonus=10.0, best_progress_coef=0.0),
    "shaped":   dict(time_penalty=0.02, wall_penalty=0.1, goal_bonus=20.0, best_progress_coef=0.5),
}


class QNetwork(nn.Module):
    """MLP: observation -> one Q-value per action."""
    def __init__(self, n_in: int, n_out: int = 8, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(n_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, n_out)
        for layer in (self.fc1, self.fc2):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class ReplayBuffer:
    """Circular buffer of (obs, action, reward, next_obs, terminated)."""
    def __init__(self, capacity: int, n_features: int):
        self.capacity = int(capacity)
        self.s = np.zeros((capacity, n_features), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, n_features), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0

    def add(self, s, a, r, s2, terminated):
        i = self.idx
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.s2[i] = s2
        # 'truncated' is NOT stored as done: we keep bootstrapping at the time limit.
        self.done[i] = float(terminated)
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        ids = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.s[ids], device=device),
            torch.as_tensor(self.a[ids], device=device),
            torch.as_tensor(self.r[ids], device=device),
            torch.as_tensor(self.s2[ids], device=device),
            torch.as_tensor(self.done[ids], device=device),
        )


class Symmetry:
    """One of the 8 elements of the square's symmetry group D4 (rotation k*90 deg, then mirror).

    These transformations exactly permute the 8 actions and the 8 rays, so the
    agent can train in a rotated/mirrored frame without changing the environment:
    the observation is transformed, the agent picks a' in that frame, and
    g^-1(a') is executed in the environment.
    """
    ROT90 = np.array([[0.0, -1.0], [1.0, 0.0]])

    def __init__(self, k: int, flip: bool, layout: dict):
        sigma = np.arange(8)
        M = np.eye(2)
        if flip:                       # mirror x -> -x: N<->N, NE<->NW, E<->W ...
            sigma = (8 - sigma) % 8
            M = np.diag([-1.0, 1.0])
        sigma = (sigma + 6 * k) % 8    # rotation +90 deg: N->W, E->N ...
        M = np.linalg.matrix_power(self.ROT90, k) @ M
        # Check: M @ direction_i == direction_sigma(i)
        assert np.allclose(DIRECTIONS @ M.T, DIRECTIONS[sigma]), "Inconsistent symmetry"
        self.k, self.flip = int(k), bool(flip)
        self.M, self.sigma, self.inv = M, sigma, np.argsort(sigma)
        self.vector_starts = layout["vector_starts"]
        self.r0, self.r1 = layout["rays"]
        self.identity = (k == 0 and not flip)

    @property
    def name(self) -> str:
        return f"r{90*self.k}{'f' if self.flip else ''}"

    def obs(self, o: np.ndarray) -> np.ndarray:
        if self.identity:
            return o
        out = o.copy()
        for i in self.vector_starts:
            out[i:i+2] = self.M @ o[i:i+2]
        out[self.r0 + self.sigma] = o[self.r0:self.r1]
        return out

    def action_to_env(self, a: int) -> int:
        return int(a) if a >= 8 else int(self.inv[a])


class Curriculum:
    """Start distance (along the path) that grows with the recent success rate."""
    def __init__(self, env: VMRVesselEnv, args):
        self.env = env
        self.enabled = bool(args.curriculum)
        self.low, self.high = args.local_min_mm, args.local_max_mm
        self.current = min(args.curriculum_start_mm, self.high) if self.enabled else self.high
        self.step_mm = args.curriculum_step_mm
        self.threshold = args.curriculum_threshold
        self.recent = deque(maxlen=args.curriculum_window)
        self._apply()

    def _apply(self):
        self.env.local_distance_mm = (self.low, max(self.low, self.current))

    def update(self, success: bool) -> bool:
        if not self.enabled or self.current >= self.high:
            return False
        self.recent.append(float(success))
        if len(self.recent) == self.recent.maxlen and np.mean(self.recent) >= self.threshold:
            self.current = min(self.high, self.current + self.step_mm)
            self.recent.clear()
            self._apply()
            return True
        return False


def epsilon_at(n_update_phase_steps: int, cfg: dict) -> float:
    frac = np.clip(n_update_phase_steps / max(1, cfg["eps_decay_steps"]), 0.0, 1.0)
    return float(cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"]))


def greedy_action(qnet: QNetwork, obs: np.ndarray, device: torch.device) -> int:
    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        return int(qnet(x).argmax(dim=1).item())


class AntiLoopPolicy:
    """Anti-loop layer used at EVALUATION only (hand-written rule, not learned).

    The greedy policy and the simulator are deterministic: if the robot comes
    back to a situation it has already seen, it repeats the same actions forever
    (pushing against a wall, back-and-forth, cycles).
    Tabu rule: for each visited cell (grid of size `cell_mm`), remember the
    actions already played from that cell. First visit = greedy action
    (unchanged behaviour). Revisit = best action (by Q-value) not yet tried from
    that cell. No randomness. Reported separately from the greedy DQN.
    """
    def __init__(self, qnet: QNetwork, env: VMRVesselEnv, device: torch.device, cell_mm: float = 0.1):
        self.qnet, self.env, self.device, self.cell_mm = qnet, env, device, float(cell_mm)
        self.tried: dict[tuple, set] = {}
        self.n_overrides = 0  # number of steps where the rule replaced the greedy action

    def __call__(self, obs: np.ndarray) -> int:
        if self.env.t == 0:  # new episode
            self.tried.clear()
        key = tuple(np.round(np.asarray(self.env.pos) / self.cell_mm).astype(int))
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.qnet(x)[0].cpu().numpy()
        ranking = [int(a) for a in np.argsort(-q)]
        done = self.tried.setdefault(key, set())
        if len(done) >= len(ranking):
            done.clear()  # every action already tried here: restart the cycle
        action = next(a for a in ranking if a not in done)
        if action != ranking[0]:
            self.n_overrides += 1
        done.add(action)
        return action


def train_step(qnet, target_net, optimizer, replay, cfg, device) -> float:
    s, a, r, s2, terminated = replay.sample(cfg["batch_size"], device)
    predicted = qnet(s).gather(1, a[:, None]).squeeze(1)
    with torch.no_grad():
        # Double DQN: the online network picks the action, the target network evaluates it.
        next_actions = qnet(s2).argmax(dim=1, keepdim=True)
        next_q = target_net(s2).gather(1, next_actions).squeeze(1)
        targets = r + cfg["gamma"] * (1.0 - terminated) * next_q
    loss = F.smooth_l1_loss(predicted, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(qnet.parameters(), cfg["grad_clip"])
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def soft_update(target_net, qnet, tau: float):
    for dst, src in zip(target_net.parameters(), qnet.parameters()):
        dst.mul_(1.0 - tau).add_(tau * src)


def reward_settings(args) -> dict:
    """Reward preset, plus any explicit command-line overrides."""
    settings = dict(REWARD_PRESETS[args.reward])
    for key in ("time_penalty", "wall_penalty", "goal_bonus", "best_progress_coef"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = float(value)
    settings["oscillation_penalty"] = float(args.oscillation_penalty)
    settings["oscillation_window"] = int(args.oscillation_window)
    return settings


def env_kwargs(args) -> dict:
    return dict(
        start_mode=args.start_mode,
        local_distance_mm=(args.local_min_mm, args.local_max_mm),
        robot_radius_mm=args.robot_radius_mm,
        speed_mm_per_step=args.speed_mm_per_step,
        flow_mode="none",  # geometry only, no blood flow
        motion_noise_mm=0.0,
        observation_mode="basic",
        lidar_mode=args.lidar_mode,
        max_ray_mm=args.max_ray_mm,
        ray_step_mm=args.ray_step_mm,
        max_steps=args.max_steps,
        goal_radius_mm=args.goal_radius_mm,
        n_actions=args.n_actions,
        memory=args.memory,
        guidance=args.guidance,
        scale_mode=args.scale_mode,
        **reward_settings(args),
    )


def make_env(model_ids: list[str], args) -> VMRVesselEnv:
    paths = [Path(args.data_root) / mid for mid in model_ids]
    for path in paths:
        for name in ("artery_graph.json", "artery_map.npz"):
            if not (path / name).is_file():
                raise FileNotFoundError(f"Missing file: {path / name}")
    return VMRVesselEnv(model_dirs=paths, seed=args.seed, **env_kwargs(args))


def build_fixed_tasks(env: VMRVesselEnv, n_targets_per_model: int,
                      local_distances_mm: list[float], include_full: bool = False) -> list[dict]:
    """Reproducible scenarios, balanced across geometries (no random resets).

    start_distance_mm is capped at the total route length so that no start
    position falls outside the route.
    """
    tasks = []
    for model_id in env.model_ids:
        geo = env.geometries[model_id]
        leaves = sorted(map(int, geo.graph["outlet_nodes"]))
        count = min(len(leaves), n_targets_per_model)
        selected = [leaves[i] for i in np.linspace(0, len(leaves)-1, count, dtype=int)]
        for target_node in selected:
            route = env._root_path_edges(geo, target_node)
            # Same summation as env._select_start (np.sum), so the cap below never
            # exceeds the length recomputed by the environment.
            length = float(np.array([geo.edge_data[e]["length"] for e in route], dtype=float).sum())
            for distance in local_distances_mm:
                d = min(float(distance), length)
                options = dict(model_id=model_id, target_node=target_node,
                               start_mode="local", start_distance_mm=d)
                try:
                    env.reset(seed=1234, options=options)
                except ValueError as exc:
                    raise ValueError(f"Invalid fixed scenario {options}: {exc}") from exc
                tasks.append(options)
            if include_full:
                options = dict(model_id=model_id, target_node=target_node,
                               start_mode="full")
                env.reset(seed=1234, options=options)
                tasks.append(options)
    if not tasks:
        raise ValueError("No evaluation task could be built")
    return tasks


def evaluate_fixed(env: VMRVesselEnv, policy: Callable[[np.ndarray], int],
                   tasks: list[dict], base_seed: int = 11000) -> tuple[dict, list[dict]]:
    """Greedy evaluation (no epsilon, no augmentation) on a fixed list of targets/starts.

    'path_length_mm' is measured in 2D and 'geodesic_mm' in 3D, so their ratio
    is not a valid path-efficiency metric.
    """
    rows = []
    for k, task in enumerate(tasks):
        obs, _ = env.reset(seed=base_seed+k, options=task)
        d0 = max(float(env.initial_distance_mm), 1e-9)
        ep_reward = 0.0
        finished = False
        while not finished:
            action = int(policy(obs))
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            finished = terminated or truncated
        remaining = float(info["geodesic_mm"])
        rows.append({
            "model_id": str(info["model_id"]),
            "target_node": int(info["target_node"]),
            "start_mode": str(task["start_mode"]),
            "start_distance_mm": float(task.get("start_distance_mm", d0)),
            "success": int(info["reached"]),
            "steps": int(env.t),
            "contacts": int(info["n_contacts"]),
            "oscillations": int(info["n_oscillations"]),
            "contacts_per_100_steps": 100.0 * int(info["n_contacts"]) / max(env.t, 1),
            "initial_graph_distance_3d_mm": d0,
            "remaining_graph_distance_3d_mm": remaining,
            "remaining_fraction": remaining / d0,
            "travelled_distance_2d_mm": float(info["path_length_mm"]),
            "return": ep_reward,
        })
    return summarize(rows), rows


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Evaluation without episodes")
    successful = [r for r in rows if r["success"]]
    total_steps = max(1, sum(r["steps"] for r in rows))
    return dict(
        n_tasks=len(rows),
        success_rate=float(np.mean([r["success"] for r in rows])),
        mean_remaining_fraction=float(np.mean([r["remaining_fraction"] for r in rows])),
        contacts_per_100_steps=100.0 * sum(r["contacts"] for r in rows) / total_steps,
        oscillations_per_100_steps=100.0 * sum(r["oscillations"] for r in rows) / total_steps,
        mean_steps_success=float(np.mean([r["steps"] for r in successful])) if successful else None,
        mean_distance_2d_success_mm=(float(np.mean([r["travelled_distance_2d_mm"] for r in successful]))
                                     if successful else None),
    )


def score_for_checkpoint(m: dict) -> tuple:
    """Success rate first; ties broken by remaining distance, contacts, then steps."""
    steps = m["mean_steps_success"]
    return (m["success_rate"], -m["mean_remaining_fraction"],
            -m["contacts_per_100_steps"], -(steps if steps is not None else 1e9))


def append_csv(path: Path, row: dict):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_checkpoint(path: Path, model: QNetwork, *, step: int, args, cfg: dict, metric: dict):
    torch.save({
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "n_features": int(model.fc1.in_features),
        "n_actions": int(model.out.out_features),
        "hidden": int(model.fc1.out_features),
        "global_steps": int(step),
        "train_model_ids": list(args.train_models),
        "environment_settings": env_kwargs(args),
        "augment": bool(args.augment),
        "curriculum": bool(args.curriculum),
        "config": cfg,
        "validation": metric,
    }, path)


def evaluate_and_save(env, qnet, device, tasks, out: Path, prefix: str, base_seed: int,
                      model_ids: list[str], antiloop_cell_mm: float = 0.0) -> dict:
    """Evaluate greedily, or with AntiLoopPolicy when antiloop_cell_mm > 0."""
    if antiloop_cell_mm > 0:
        policy = AntiLoopPolicy(qnet, env, device, antiloop_cell_mm)
    else:
        policy = lambda obs: greedy_action(qnet, obs, device)
    metrics, rows = evaluate_fixed(env, policy, tasks, base_seed=base_seed)
    if antiloop_cell_mm > 0:
        metrics["antiloop_cell_mm"] = float(antiloop_cell_mm)
        metrics["antiloop_overrides"] = int(policy.n_overrides)
    metrics["by_model"] = {m: summarize([r for r in rows if r["model_id"] == m])
                           for m in model_ids if any(r["model_id"] == m for r in rows)}
    write_csv(out / f"{prefix}_tasks.csv", rows)
    (out / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def post_training_eval(args, qnet, device, out: Path, validation_env) -> None:
    """Final evaluation (last.pt = current qnet weights), then held-out test."""
    # Final evaluation of the LAST checkpoint (no model selection on these tasks),
    # on start distances different from validation. This is the metric used to
    # compare ablation experiments.
    if args.final_eval_per_model > 0:
        final_tasks = build_fixed_tasks(validation_env, args.final_eval_per_model,
                                        args.final_eval_distances_mm,
                                        include_full=args.final_eval_full)
        final = evaluate_and_save(validation_env, qnet, device, final_tasks, out,
                                  "final_eval", base_seed=20000, model_ids=args.train_models)
        print(f"Final evaluation (last.pt, {final['n_tasks']} tasks): "
              f"success={final['success_rate']:.1%} | contacts/100={final['contacts_per_100_steps']:.2f}"
              f" | osc/100={final['oscillations_per_100_steps']:.2f}", flush=True)
        if args.antiloop:
            final_al = evaluate_and_save(validation_env, qnet, device, final_tasks, out,
                                         "final_eval_antiloop", base_seed=20000,
                                         model_ids=args.train_models,
                                         antiloop_cell_mm=args.antiloop_cell_mm)
            print(f"Final evaluation + anti-loop: success={final_al['success_rate']:.1%}"
                  f" | contacts/100={final_al['contacts_per_100_steps']:.2f}"
                  f" | overrides={final_al['antiloop_overrides']}", flush=True)

    # Held-out test, run only after training. The checkpoint is never selected
    # on test results.
    if args.test_models:
        test_env = make_env(args.test_models, args)
        test_tasks = build_fixed_tasks(test_env, args.test_per_model,
                                      args.test_distances_mm or args.val_distances_mm,
                                      include_full=args.test_full)
        # 'last' (current weights, same checkpoint as final_eval -> seen vs unseen
        # comparison with the same model), then 'best' (selected on the training
        # arteries' validation). Files: heldout_test_last_* and heldout_test_*.
        plan = [(t, p) for t, p in (("last", "heldout_test_last"), ("best", "heldout_test"))
                if t in args.test_checkpoints]
        for tag, prefix in plan:
            if tag == "best":
                best = torch.load(out / "best.pt", map_location=device, weights_only=True)
                qnet.load_state_dict(best["model_state_dict"])
            test = evaluate_and_save(test_env, qnet, device, test_tasks, out, prefix,
                                     base_seed=30000, model_ids=args.test_models)
            print(f"Held-out {args.test_models} ({tag}.pt): success={test['success_rate']:.1%} "
                  f"(n={test['n_tasks']})", flush=True)
            if args.antiloop:
                test_al = evaluate_and_save(test_env, qnet, device, test_tasks, out,
                                            f"{prefix}_antiloop", base_seed=30000,
                                            model_ids=args.test_models,
                                            antiloop_cell_mm=args.antiloop_cell_mm)
                print(f"Held-out ({tag}.pt) + anti-loop: success={test_al['success_rate']:.1%} "
                      f"| overrides={test_al['antiloop_overrides']}", flush=True)


def eval_only(args) -> Path:
    """Redo the final evaluation and held-out test from existing last.pt/best.pt,
    without retraining (same arguments as for training)."""
    device = torch.device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    out = Path(args.out)
    ckpt = torch.load(out / "last.pt", map_location=device, weights_only=True)
    qnet = QNetwork(ckpt["n_features"], ckpt["n_actions"], ckpt["hidden"]).to(device)
    qnet.load_state_dict(ckpt["model_state_dict"])
    qnet.eval()
    validation_env = make_env(args.train_models, args)
    validation_env.local_distance_mm = (args.local_min_mm, args.local_max_mm)
    if validation_env.n_features != ckpt["n_features"]:
        raise ValueError("Checkpoint does not match the arguments (observation size)")
    print(f"Evaluation only of {out / 'last.pt'} (step {ckpt['global_steps']})", flush=True)
    post_training_eval(args, qnet, device, out, validation_env)
    return out


def train(args):
    if set(args.train_models) & set(args.test_models):
        raise ValueError("A test artery cannot also be a training artery")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    cfg = dict(CONFIG, total_steps=args.steps, eval_every_steps=args.eval_every,
               seed=args.seed, warmup_steps=args.warmup, eps_decay_steps=args.eps_decay,
               gamma=args.gamma, lr=args.lr, buffer_size=args.buffer_size,
               hidden=args.hidden, batch_size=args.batch_size)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("validation_history.csv", "train_episodes.csv"):
        if (out / stale).exists():
            (out / stale).unlink()  # otherwise append_csv would extend an old run
    (out / "run_settings.json").write_text(json.dumps({
        "args": vars(args), "cfg": cfg, "env": env_kwargs(args),
    }, indent=2, default=str), encoding="utf-8")

    training_env = make_env(args.train_models, args)
    validation_env = make_env(args.train_models, args)  # separate env instance
    validation_env.local_distance_mm = (args.local_min_mm, args.local_max_mm)
    validation_tasks = build_fixed_tasks(validation_env, args.val_per_model,
                                          args.val_distances_mm, include_full=args.val_full)
    (out / "validation_tasks.json").write_text(json.dumps(validation_tasks, indent=2), encoding="utf-8")
    curriculum = Curriculum(training_env, args)
    obs0, _ = training_env.reset(seed=args.seed)
    n_features = len(obs0)
    n_actions = training_env.n_actions
    if n_features != training_env.n_features:
        raise ValueError("Inconsistent observation size")
    qnet = QNetwork(n_features, n_actions, cfg["hidden"]).to(device)
    target_net = QNetwork(n_features, n_actions, cfg["hidden"]).to(device)
    target_net.load_state_dict(qnet.state_dict())
    target_net.eval()
    optimizer = torch.optim.Adam(qnet.parameters(), lr=cfg["lr"])
    replay = ReplayBuffer(cfg["buffer_size"], n_features)
    symmetries = [Symmetry(k, f, training_env.obs_layout) for f in (False, True) for k in range(4)]
    identity = symmetries[0]
    sym_rng = random.Random(args.seed + 7)
    best_score = None
    latest_metrics = None
    global_step = 0
    ep_idx = 0
    next_eval_step = cfg["eval_every_steps"]
    t0 = time.monotonic()
    print(f"Training on {args.train_models} | obs={n_features} | actions={n_actions}"
          f" | reward={reward_settings(args)} | augment={args.augment}"
          f" | curriculum={args.curriculum} | device={device}", flush=True)
    print(f"Fixed validation: {len(validation_tasks)} scenarios on the training arteries (not held-out)", flush=True)

    def do_validation():
        nonlocal best_score, latest_metrics
        metrics, rows = evaluate_fixed(validation_env,
            lambda obs: greedy_action(qnet, obs, device), validation_tasks)
        latest_metrics = metrics
        rank = score_for_checkpoint(metrics)
        by_model = {m: summarize([r for r in rows if r["model_id"] == m])
                    for m in args.train_models}
        for model_id, m in [("overall", metrics), *by_model.items()]:
            append_csv(out / "validation_history.csv", dict(step=global_step,
                model_id=model_id, **m))
        if best_score is None or rank > best_score:
            best_score = rank
            save_checkpoint(out / "best.pt", qnet, step=global_step, args=args,
                            cfg=cfg, metric=metrics)
        print(f"step {global_step:>7} | val success={metrics['success_rate']:.1%}"
              f" | remaining={metrics['mean_remaining_fraction']:.3f}"
              f" | contacts/100={metrics['contacts_per_100_steps']:.2f}"
              f" | osc/100={metrics['oscillations_per_100_steps']:.2f}"
              f" | curriculum<= {curriculum.current:.1f}"
              f" | time={time.monotonic()-t0:.1f}s", flush=True)
        return metrics

    if args.random_baseline:
        baseline_rng = np.random.default_rng(args.seed + 90_000)
        baseline, baseline_rows = evaluate_fixed(
            validation_env,
            lambda obs: int(baseline_rng.integers(n_actions)),
            validation_tasks)
        write_csv(out / "random_baseline_tasks.csv", baseline_rows)
        (out / "random_baseline_metrics.json").write_text(
            json.dumps(baseline, indent=2), encoding="utf-8")
        print(f"Random agent (validation): success={baseline['success_rate']:.1%}", flush=True)

    recent_losses = deque(maxlen=500)
    epsilon = cfg["eps_start"]
    while global_step < cfg["total_steps"]:
        # Round-robin over arteries: same number of episodes per artery.
        model_id = args.train_models[ep_idx % len(args.train_models)]
        obs, initial_info = training_env.reset(seed=args.seed + 100 + ep_idx,
                                               options={"model_id": model_id})
        sym = sym_rng.choice(symmetries) if args.augment else identity
        obs_t = sym.obs(obs)
        initial_distance = float(training_env.initial_distance_mm)
        episode_return = 0.0
        done = False
        last_info = initial_info
        step_in_episode = 0
        while not done and global_step < cfg["total_steps"]:
            epsilon = (1.0 if global_step < cfg["warmup_steps"] else
                       epsilon_at(global_step-cfg["warmup_steps"], cfg))
            action_t = (random.randrange(n_actions) if random.random() < epsilon
                        else greedy_action(qnet, obs_t, device))
            obs2, reward, terminated, truncated, last_info = training_env.step(
                sym.action_to_env(action_t))
            obs2_t = sym.obs(obs2)
            replay.add(obs_t, action_t, reward, obs2_t, terminated)
            obs_t = obs2_t
            global_step += 1
            step_in_episode += 1
            episode_return += float(reward)
            done = bool(terminated or truncated)
            if global_step >= cfg["warmup_steps"] and replay.size >= cfg["batch_size"]:
                recent_losses.append(train_step(qnet, target_net, optimizer, replay, cfg, device))
                soft_update(target_net, qnet, cfg["tau"])
            if global_step >= next_eval_step:
                do_validation()
                next_eval_step += cfg["eval_every_steps"]
        success = bool(last_info["reached"])
        append_csv(out / "train_episodes.csv", dict(
            episode=ep_idx, global_steps=global_step, model_id=model_id,
            target_node=int(last_info["target_node"]), start_mode=str(last_info["start_mode"]),
            finished=int(done), success=int(success), steps=step_in_episode,
            initial_graph_distance_3d_mm=initial_distance,
            remaining_graph_distance_3d_mm=float(last_info["geodesic_mm"]),
            contacts=int(last_info["n_contacts"]),
            oscillations=int(last_info["n_oscillations"]),
            travelled_distance_2d_mm=float(last_info["path_length_mm"]),
            episode_return=episode_return, epsilon=epsilon,
            symmetry=sym.name, curriculum_max_mm=curriculum.current,
            mean_recent_loss=float(np.mean(recent_losses)) if recent_losses else None,
        ))
        if done and curriculum.update(success):
            print(f"  curriculum -> start distance up to {curriculum.current:.1f} (step {global_step})", flush=True)
        ep_idx += 1
        if ep_idx % max(1, args.print_every_episodes) == 0:
            print(f"episodes={ep_idx:>4} steps={global_step:>7}"
                  f" model={model_id} return={episode_return:+.2f}"
                  f" success={success} eps={epsilon:.3f}", flush=True)

    # Always validate and save at the end, even for a very short run.
    if latest_metrics is None or global_step % cfg["eval_every_steps"]:
        do_validation()
    save_checkpoint(out / "last.pt", qnet, step=global_step, args=args, cfg=cfg,
                    metric=latest_metrics or {})
    print(f"Models and logs saved in {out.resolve()}", flush=True)

    post_training_eval(args, qnet, device, out, validation_env)
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-root", default=str(Path(__file__).resolve().parent.parent / "data" / "processed"),
                   help="Folder containing 0028/, 0029/, ...")
    p.add_argument("--train-models", nargs="+", default=["0028", "0029"])
    p.add_argument("--test-models", nargs="*", default=[], help="Arteries never seen during training")
    # Budget / DQN
    p.add_argument("--steps", type=int, default=CONFIG["total_steps"], help="Number of environment steps")
    p.add_argument("--eval-every", type=int, default=CONFIG["eval_every_steps"])
    p.add_argument("--warmup", type=int, default=CONFIG["warmup_steps"])
    p.add_argument("--eps-decay", type=int, default=CONFIG["eps_decay_steps"])
    p.add_argument("--gamma", type=float, default=CONFIG["gamma"])
    p.add_argument("--lr", type=float, default=CONFIG["lr"])
    p.add_argument("--buffer-size", type=int, default=CONFIG["buffer_size"])
    p.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    p.add_argument("--hidden", type=int, default=CONFIG["hidden"])
    # Environment (lengths in data units, i.e. cm)
    p.add_argument("--start-mode", choices=["local", "mixed", "full"], default="local")
    p.add_argument("--local-min-mm", type=float, default=2.0, help="Min start distance (local mode)")
    p.add_argument("--local-max-mm", type=float, default=12.0, help="Max start distance (local mode)")
    p.add_argument("--max-steps", type=int, default=300, help="Max steps per episode")
    p.add_argument("--speed-mm-per-step", type=float, default=0.20)
    p.add_argument("--robot-radius-mm", type=float, default=0.0)
    p.add_argument("--goal-radius-mm", type=float, default=0.35)
    p.add_argument("--lidar-mode", choices=["hybrid", "topology", "edge"], default="hybrid")
    p.add_argument("--max-ray-mm", type=float, default=2.5)
    p.add_argument("--ray-step-mm", type=float, default=0.20)
    # Ablation factors
    p.add_argument("--n-actions", type=int, choices=[8, 9], default=8, help="8 = no DRIFT action")
    p.add_argument("--reward", choices=sorted(REWARD_PRESETS), default="original")
    p.add_argument("--time-penalty", type=float, default=None, help="Overrides the preset")
    p.add_argument("--wall-penalty", type=float, default=None, help="Overrides the preset")
    p.add_argument("--goal-bonus", type=float, default=None, help="Overrides the preset")
    p.add_argument("--best-progress-coef", type=float, default=None, help="Overrides the preset")
    p.add_argument("--oscillation-penalty", type=float, default=0.0)
    p.add_argument("--oscillation-window", type=int, default=2, help="2 = back to the t-2 position")
    p.add_argument("--memory", action="store_true", help="+2 features: last displacement")
    p.add_argument("--guidance", action="store_true", help="+4 features: centerline guidance")
    p.add_argument("--scale-mode", choices=["absolute", "radius"], default="absolute",
                   help="radius = step, rays, guidance, goal and reward in units of the vessel "
                        "radius (scale invariance across anatomies)")
    p.add_argument("--test-checkpoints", nargs="+", choices=["last", "best"], default=["last", "best"],
                   help="Checkpoints evaluated on the held-out arteries")
    p.add_argument("--augment", action="store_true", help="D4 symmetry augmentation")
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--curriculum-start-mm", type=float, default=4.0)
    p.add_argument("--curriculum-step-mm", type=float, default=2.0)
    p.add_argument("--curriculum-threshold", type=float, default=0.6)
    p.add_argument("--curriculum-window", type=int, default=30)
    # Evaluation
    p.add_argument("--val-per-model", type=int, default=4, help="Number of fixed outlets per artery")
    p.add_argument("--val-distances-mm", nargs="+", type=float, default=[4.0, 8.0])
    p.add_argument("--val-full", action="store_true",
                   help="Also validate on the full route (inlet -> outlet)")
    p.add_argument("--final-eval-per-model", type=int, default=8, help="0 = no final evaluation")
    p.add_argument("--final-eval-distances-mm", nargs="+", type=float, default=[3.0, 6.0, 10.0])
    p.add_argument("--final-eval-full", action="store_true",
                   help="Also evaluate on the full route (inlet -> outlet)")
    p.add_argument("--antiloop", action="store_true",
                   help="Also evaluate with the anti-loop rule (files *_antiloop_*)")
    p.add_argument("--antiloop-cell-mm", type=float, default=0.1,
                   help="Cell size of the anti-loop rule")
    p.add_argument("--test-per-model", type=int, default=8)
    p.add_argument("--test-full", action="store_true")
    p.add_argument("--test-distances-mm", nargs="+", type=float, default=None,
                   help="Start distances for the held-out test (default: validation distances)")
    # Misc
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--threads", type=int, default=0, help="torch threads (0 = default; use 1 for parallel runs)")
    p.add_argument("--random-baseline", action="store_true")
    p.add_argument("--print-every-episodes", type=int, default=10)
    p.add_argument("--out", default="../results/dqn_run")
    p.add_argument("--eval-only", action="store_true",
                   help="Do not train: reload <out>/last.pt (and best.pt) and redo the "
                        "final evaluation + held-out test")
    a = p.parse_args(argv)
    if a.steps <= 0 or a.eval_every <= 0 or a.warmup < 0 or a.eps_decay <= 0:
        p.error("steps, eval-every and eps-decay must be positive; warmup >= 0")
    if not a.train_models or len(a.train_models) != len(set(a.train_models)):
        p.error("train-models must contain unique artery IDs")
    if a.val_per_model < 1 or a.test_per_model < 1 or not all(d > 0 for d in a.val_distances_mm):
        p.error("val-per-model, test-per-model and val-distances-mm must be positive")
    if not 0 < a.local_min_mm <= a.local_max_mm:
        p.error("0 < local-min-mm <= local-max-mm required")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA not available")
    if a.device == "mps" and not torch.backends.mps.is_available():
        p.error("MPS not available")
    return a


if __name__ == "__main__":
    _args = parse_args()
    eval_only(_args) if _args.eval_only else train(_args)
