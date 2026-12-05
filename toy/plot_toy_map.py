"""Figure of the toy Y-shaped vessel and its geodesic distance map.

    python plot_toy_map.py        (from toy/, writes toy_map.png)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from toy_env import ToyVesselEnv


def main(out="toy_map.png"):
    env = ToyVesselEnv(target_branch=0)
    env.reset()
    (sx, sy), (tx, ty), (ox, oy) = env.start, env.targets[0], env.targets[1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5.5))
    ax1.imshow(env.grid, cmap="gray", origin="upper")
    ax1.plot(sx, sy, "o", ms=10, color="tab:blue", label="start")
    ax1.plot(tx, ty, "*", ms=16, color="tab:red", label="target")
    ax1.plot(ox, oy, "*", ms=16, color="tab:orange", label="other branch")
    ax1.set_title("Map (white = vessel, black = wall)")
    ax1.legend(loc="lower right", fontsize=9)

    geo = np.where(np.isfinite(env.geo), env.geo, np.nan)
    im = ax2.imshow(geo, cmap="viridis", origin="upper")
    ax2.plot(sx, sy, "o", ms=10, color="tab:blue")
    ax2.plot(tx, ty, "*", ms=16, color="tab:red")
    ax2.plot(ox, oy, "*", ms=16, color="tab:orange")
    ax2.set_title("Geodesic distance to the target (cells)")
    fig.colorbar(im, ax=ax2, fraction=0.05)

    for ax in (ax1, ax2):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
