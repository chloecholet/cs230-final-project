"""Synthetic toy environment: a straight vessel that splits into a Y.

Used for the milestone proof of concept, before moving to real VMR arteries.

Gymnasium-style interface:
    obs, info = env.reset(seed=None)
    obs, reward, terminated, truncated, info = env.step(action)

Conventions
-----------
- Map: numpy array (H, W), 1 = inside the vessel (free), 0 = wall.
- Coordinates: (x, y) = (column, row) as floats; y grows DOWNWARD
  (image convention), so "N" decreases y.
- The robot is a point; its position is continuous, the map is discrete.
"""

import heapq
import math

import numpy as np

# 8 propulsion headings (unit vectors, y downward) + passive drift.
DIRECTIONS = {
    "N": (0.0, -1.0), "NE": (1.0, -1.0), "E": (1.0, 0.0), "SE": (1.0, 1.0),
    "S": (0.0, 1.0), "SW": (-1.0, 1.0), "W": (-1.0, 0.0), "NW": (-1.0, -1.0),
}
ACTION_NAMES = list(DIRECTIONS) + ["DRIFT"]
N_ACTIONS = len(ACTION_NAMES)  # 9
N_FEATURES = 11                # dx, dy, dist + 8 rays
_UNIT = [np.array(v) / np.linalg.norm(v) for v in DIRECTIONS.values()]


# --------------------------------------------------------------------------
# Map construction
# --------------------------------------------------------------------------
def _segment_distance(px, py, ax, ay, bx, by):
    """Distance from each point (px, py) to the segment [A, B] (vectorized)."""
    abx, aby = bx - ax, by - ay
    t = ((px - ax) * abx + (py - ay) * aby) / (abx**2 + aby**2)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - (ax + t * abx), py - (ay + t * aby))


def make_y_map(H=60, W=50, half_width=3.0):
    """Vertical trunk at the bottom, then a Y-shaped bifurcation upward.

    Returns (grid, start, targets): start = bottom of the trunk, targets = ends
    of the two branches.
    """
    ys, xs = np.mgrid[0:H, 0:W].astype(float)
    cx = W / 2
    junction = (cx, H * 0.55)
    segments = [
        ((cx, H - 3), junction),               # trunk
        (junction, (W * 0.16, 4.0)),           # left branch
        (junction, (W * 0.84, 4.0)),           # right branch
    ]
    grid = np.zeros((H, W), dtype=np.uint8)
    for (ax, ay), (bx, by) in segments:
        grid[_segment_distance(xs, ys, ax, ay, bx, by) <= half_width] = 1
    start = (cx, H - 4.0)
    targets = [(W * 0.16, 5.0), (W * 0.84, 5.0)]
    return grid, start, targets


# --------------------------------------------------------------------------
# Geodesic distance (8-connected Dijkstra on free cells)
# --------------------------------------------------------------------------
def geodesic_distance(grid, target_cell):
    H, W = grid.shape
    dist = np.full((H, W), np.inf)
    ty, tx = target_cell
    dist[ty, tx] = 0.0
    heap = [(0.0, ty, tx)]
    moves = [(dy, dx, math.hypot(dy, dx))
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        for dy, dx, c in moves:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and grid[ny, nx]:
                if d + c < dist[ny, nx]:
                    dist[ny, nx] = d + c
                    heapq.heappush(heap, (d + c, ny, nx))
    return dist


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
class ToyVesselEnv:
    def __init__(
        self,
        speed=1.0,              # displacement per propulsion step (cells)
        flow=(0.0, -0.1),       # constant flow (passive drift), upward here
        max_steps=300,
        target_radius=2.0,      # goal radius (cells)
        max_ray=None,           # ray range (default: 3 x vessel width)
        target_branch=0,        # 0 = left, 1 = right, None = random
        # reward
        progress_coef=1.0,
        time_penalty=0.01,
        wall_penalty=0.5,
        goal_bonus=10.0,
    ):
        self.grid, self.start, self.targets = make_y_map()
        self.H, self.W = self.grid.shape
        self.speed = speed
        self.flow = np.array(flow, dtype=float)
        self.max_steps = max_steps
        self.target_radius = target_radius
        self.target_branch = target_branch
        self.progress_coef = progress_coef
        self.time_penalty = time_penalty
        self.wall_penalty = wall_penalty
        self.goal_bonus = goal_bonus

        # Normalization scales
        self.vessel_width = 2 * 3.0                      # = 2 * half_width
        self.max_ray = max_ray or 3 * self.vessel_width
        self.diag = math.hypot(self.H, self.W)

        # Precomputed geodesic distance maps, one per possible target
        self._geo_maps = [
            geodesic_distance(self.grid, (int(round(ty)), int(round(tx))))
            for tx, ty in self.targets
        ]
        self.rng = np.random.default_rng()

    # ---------------- helpers ----------------
    def is_free(self, x, y):
        ix, iy = int(math.floor(x)), int(math.floor(y))
        return 0 <= iy < self.H and 0 <= ix < self.W and self.grid[iy, ix] == 1

    def action_move(self, action):
        """One-step displacement: propulsion (except drift) + constant flow."""
        move = self.flow.copy()
        if action < 8:
            move += self.speed * _UNIT[action]
        return move

    def path_is_free(self, pos, move, step=0.25):
        """True if the whole segment [pos, pos + move] stays inside the vessel."""
        n_sub = max(2, int(np.ceil(np.linalg.norm(move) / step)))
        return all(self.is_free(*(pos + k / n_sub * move))
                   for k in range(1, n_sub + 1))

    def geodesic(self, pos):
        return float(self.geo[int(math.floor(pos[1])), int(math.floor(pos[0]))])

    def _cast_ray(self, pos, u, step=0.25):
        """Distance to the wall along u (ray marching on the map).

        The toy map has no false 2D crossings, so plain ray marching is enough.
        The VMR simulator instead checks rays against the branch graph.
        """
        r = 0.0
        while r < self.max_ray:
            r += step
            if not self.is_free(pos[0] + r * u[0], pos[1] + r * u[1]):
                return r - step
        return self.max_ray

    def _get_obs(self):
        rel = (self.target - self.pos) / self.diag
        dist = np.linalg.norm(self.target - self.pos) / self.diag
        rays = [self._cast_ray(self.pos, u) / self.max_ray for u in _UNIT]
        return np.array([rel[0], rel[1], dist, *rays], dtype=np.float32)

    # ---------------- Gym API ----------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        b = self.target_branch
        if b is None:
            b = int(self.rng.integers(len(self.targets)))
        self.target = np.array(self.targets[b], dtype=float)
        self.geo = self._geo_maps[b]
        self.pos = np.array(self.start, dtype=float)
        self.t = 0
        self.n_contacts = 0
        return self._get_obs(), {"target_branch": b}

    def step(self, action):
        assert 0 <= action < N_ACTIONS, action
        self.t += 1
        old_geo = self.geodesic(self.pos)

        move = self.action_move(action)
        new_pos = self.pos + move

        # Collision: if the segment touches the wall, the robot stays in place.
        contact = not self.path_is_free(self.pos, move)
        if contact:
            self.n_contacts += 1
        else:
            self.pos = new_pos

        new_geo = self.geodesic(self.pos)
        progress = (old_geo - new_geo) / self.vessel_width

        reached = np.linalg.norm(self.target - self.pos) <= self.target_radius
        reward = self.progress_coef * progress - self.time_penalty
        if contact:
            reward -= self.wall_penalty
        if reached:
            reward += self.goal_bonus

        terminated = bool(reached)
        truncated = (not terminated) and self.t >= self.max_steps
        info = {"contact": contact, "reached": bool(reached),
                "geodesic": new_geo, "n_contacts": self.n_contacts}
        return self._get_obs(), float(reward), terminated, truncated, info

    # ---------------- display ----------------
    def render_ascii(self):
        chars = np.where(self.grid == 1, ".", "#").astype(object)
        tx, ty = self.target.astype(int)
        chars[ty, tx] = "T"
        px, py = int(self.pos[0]), int(self.pos[1])
        chars[py, px] = "R"
        print("\n".join("".join(row) for row in chars))
