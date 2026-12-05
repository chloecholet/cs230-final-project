#!/usr/bin/env python3
"""Quick Gym-style smoke test for one or more VMR maps.

Usage (from src/):
  python simulator/check_env.py ../data/processed/0028 ../data/processed/0029 ../data/processed/0030
"""
import argparse
from pathlib import Path
import numpy as np
from vessel_env import VMRVesselEnv

MAX_EDGE_HOPS = 3  # one step may cross a branch that is short in 2D (foreshortened)


def edge_hops(geo, a, b, limit=MAX_EDGE_HOPS):
    """Number of graph-adjacent edge transitions from edge a to edge b (None if > limit)."""
    ends = [{e['source_node'], e['target_node']} for e in geo.edges]
    frontier, seen = {a}, {a}
    for hops in range(1, limit + 1):
        frontier = {j for i in frontier for j in range(len(ends))
                    if j not in seen and ends[i] & ends[j]}
        if b in frontier:
            return hops
        seen |= frontier
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folders', nargs='+', type=Path)
    ap.add_argument('--radius-mm', type=float, default=0.0)
    args = ap.parse_args()
    for i, folder in enumerate(args.folders):
        env = VMRVesselEnv(folder, robot_radius_mm=args.radius_mm,
                           start_mode='local', lidar_mode='hybrid',
                           flow_mode='none', max_steps=100, seed=42+i,
                           n_actions=9)  # 9 = with DRIFT, to test the no-op
        model = folder.name
        obs, info = env.reset(seed=42+i)
        assert obs.shape == (env.n_features,), obs.shape
        assert obs.dtype == np.float32 and np.isfinite(obs).all()
        before = (env.pos.copy(), env.edge_id, env.s_3d_mm)
        # Passive action in zero flow should be a true no-op (except time penalty).
        obs, reward, term, trunc, info = env.step(8)
        assert np.allclose(env.pos, before[0]) and env.edge_id == before[1]
        assert abs(env.s_3d_mm - before[2]) < 1e-8
        assert not info['contact'] and reward <= 0
        rng = np.random.default_rng(10+i)
        contacts = 0
        for _ in range(60):
            action = int(rng.integers(env.n_actions))
            old_edge = env.edge_id
            obs, reward, term, trunc, info = env.step(action)
            assert obs.shape == (env.n_features,) and np.isfinite(obs).all()
            assert np.isfinite(reward) and np.isfinite(info['geodesic_mm'])
            assert env.geometry.free_on_edge(env.edge_id, env.pos, env.robot_radius_mm)
            if old_edge != env.edge_id:
                # Must follow the graph: adjacent edges, or through at most
                # MAX_EDGE_HOPS-1 intermediate branches that are short in 2D.
                assert edge_hops(env.geometry, old_edge, env.edge_id) is not None, \
                    f'Illegal graph transition {old_edge} -> {env.edge_id}'
            contacts += int(info['contact'])
            if term or trunc:
                break
        print(f'PASS {model}: {len(env.geometry.edges)} branches, '
              f'{len(env.geometry.graph["outlet_nodes"])} outlets; '
              f'obs={env.n_features}; steps={env.t}; contacts={contacts}; '
              f'graph={env.geometry.graph["graph_method"]}')
    print('Smoke tests completed. Run validate_map.py to check every centerline route.')

if __name__ == '__main__':
    main()
