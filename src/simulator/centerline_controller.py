#!/usr/bin/env python3
"""Reference controller with access to the complete graph/target route.

Not a learned agent: a graph-informed path-following baseline that picks among
the same 8 directions as the DQN, steering toward a centerline waypoint 0.5
units ahead. Used to check that the projected navigation task is achievable
and as the efficiency reference for the DQN.

--antiloop applies the same hand-written tabu rule as AntiLoopPolicy in
train_dqn.py (per 0.1-unit cell, never replay an action already tried there;
take the next one in the controller's cost ranking).

Usage (from src/):
  python simulator/centerline_controller.py ../data/processed/0028 ../data/processed/0029 ../data/processed/0030
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
from vessel_env import VMRVesselEnv


def one_outlet(env: VMRVesselEnv, leaf: int, antiloop: bool = False, cell_mm: float = .1):
    env.reset(options={"model_id": env.model_id, "target_node": leaf, "start_mode": "full"})
    route = env._root_path_edges(env.geometry, leaf)
    tried: dict[tuple, set] = {}
    n_overrides = 0
    while not env.done:
        geo = env.geometry
        if env.edge_id in route:
            route_idx = route.index(env.edge_id)
            length = geo.edge_data[env.edge_id]["length"]
            if env.s_3d_mm < length - .45:
                waypoint = env._xy_at_s(env.edge_id, min(length, env.s_3d_mm + .5))
            elif route_idx < len(route) - 1:
                waypoint = env._xy_at_s(route[route_idx + 1], .5)
            else:
                waypoint = env.target
        else:
            waypoint = env.target
        choices = []
        for a in range(8):
            next_xy = env.pos + env.action_move(a)
            result = geo.trace_segment(env.pos, next_xy, env.edge_id, env.s_3d_mm,
                                       robot_radius_mm=env.robot_radius_mm)
            if result.allowed:
                graph_d = geo.graph_distance_mm(result.edge_id, result.s_3d_mm, leaf)
                cost = np.linalg.norm(next_xy - waypoint) + .01 * graph_d
                if result.edge_id not in route:
                    cost += 5
                choices.append((cost, a))
        if not choices:
            break
        ranking = [a for _, a in sorted(choices)]
        action = ranking[0]
        if antiloop:
            key = tuple(np.round(np.asarray(env.pos) / cell_mm).astype(int))
            done = tried.setdefault(key, set())
            if len(done) >= len(ranking):
                done.clear()  # everything tried here: restart the cycle
            action = next(a for a in ranking if a not in done)
            done.add(action)
            n_overrides += action != ranking[0]
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return {
        'model_id': env.model_id,
        'target_node': int(leaf),
        'reached': bool(env._reached()),
        'steps': int(env.t),
        'contacts': int(env.n_contacts),
        'remaining_graph_mm': round(env.geodesic(), 4),
        'antiloop': bool(antiloop),
        'antiloop_overrides': int(n_overrides),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folders', nargs='+', type=Path)
    ap.add_argument('--speed-mm', type=float, default=.20)
    ap.add_argument('--max-steps', type=int, default=500)
    ap.add_argument('--robot-radius-mm', type=float, default=0.)
    ap.add_argument('--antiloop', action='store_true',
                    help='apply the tabu anti-loop rule (same as train_dqn.AntiLoopPolicy)')
    ap.add_argument('--antiloop-cell-mm', type=float, default=.1)
    ap.add_argument('--csv', type=Path, default=Path('centerline_baseline_results.csv'))
    args = ap.parse_args()
    results = []
    for folder in args.folders:
        env = VMRVesselEnv(folder, start_mode='full', lidar_mode='edge',
                           flow_mode='none', speed_mm_per_step=args.speed_mm,
                           max_steps=args.max_steps, robot_radius_mm=args.robot_radius_mm)
        for node in env.geometry.graph['outlet_nodes']:
            results.append(one_outlet(env, int(node), args.antiloop, args.antiloop_cell_mm))
        selected = [r for r in results if r['model_id']==folder.name]
        print(f"{folder.name}: {sum(r['reached'] for r in selected)}/{len(selected)} "
              "outlets reached with discrete-action centerline controller"
              + (" + anti-loop" if args.antiloop else ""))
        for r in selected:
            if not r['reached']:
                print(f"   UNREACHED outlet {r['target_node']}: "
                      f"steps={r['steps']} remaining_graph_mm={r['remaining_graph_mm']}")
    with args.csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"Saved {args.csv}")

if __name__ == '__main__':
    main()
