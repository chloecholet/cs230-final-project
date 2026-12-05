"""Quick check of the toy environment: random agent, plus a greedy geodesic
agent to verify that the target is reachable.

    python random_agent.py        (from toy/)
"""

import numpy as np

from toy_env import ACTION_NAMES, N_ACTIONS, N_FEATURES, ToyVesselEnv


def run_random_agent(env, n_episodes=5, seed=0):
    rng = np.random.default_rng(seed)
    results = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        assert obs.shape == (N_FEATURES,)
        total, done = 0.0, False
        while not done:
            action = int(rng.integers(N_ACTIONS))
            obs, r, terminated, truncated, info = env.step(action)
            total += r
            done = terminated or truncated
        results.append(info["reached"])
        print(f"[random] episode {ep}: target {'REACHED' if info['reached'] else 'missed'}"
              f" | steps={env.t} | return={total:+.2f} | contacts={info['n_contacts']}"
              f" | remaining geodesic={info['geodesic']:.1f}")
    print(f"Random success rate: {np.mean(results):.0%}\n")
    return results


def run_greedy_geodesic(env):
    """Pick the action that decreases the geodesic distance the most (sanity check)."""
    obs, _ = env.reset()
    total, done = 0.0, False
    while not done:
        best, best_geo = 8, float("inf")
        for a in range(N_ACTIONS):
            move = env.action_move(a)
            if env.path_is_free(env.pos, move):
                g = env.geodesic(env.pos + move)
                if g < best_geo:
                    best, best_geo = a, g
        obs, r, terminated, truncated, info = env.step(best)
        total += r
        done = terminated or truncated
    print(f"[greedy]   target {'REACHED' if info['reached'] else 'missed'}"
          f" | steps={env.t} | return={total:+.2f} | contacts={info['n_contacts']}")


if __name__ == "__main__":
    env = ToyVesselEnv(target_branch=0)
    obs, _ = env.reset()
    env.render_ascii()
    print(f"\nInitial observation ({N_FEATURES} features):", np.round(obs, 3))
    print(f"Actions ({N_ACTIONS}):", ACTION_NAMES, "\n")
    run_random_agent(env, n_episodes=5)
    run_greedy_geodesic(env)
