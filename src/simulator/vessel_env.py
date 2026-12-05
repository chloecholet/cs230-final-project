#!/usr/bin/env python3
"""Topology-aware 2D vascular navigation environment (Gymnasium-style API).

    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(action)

Required in each model directory: artery_graph.json, artery_map.npz
The *global* lumen mask is for display ONLY. All robot motion uses
VMRGeometry.trace_segment() (per-edge masks and 3D branch topology).

Coordinates: (x, y) in projected units, y increasing upwards. Lengths are
suffixed `_mm` for historical reasons but the VMR data are in centimetres.
Actions: N,NE,E,SE,S,SW,W,NW (+ DRIFT only if n_actions=9). The flow is OFF by default.
Physics are deliberately a simple kinematic proxy, not magnetic actuation/CFD.

Observation layout (see ``obs_layout``), in this order:
    [0:2]  target - pos (x, y) / observation_scale_mm
    [2]    euclidean distance / observation_scale_mm
    [3:11] 8 wall rays / max_ray_mm (directions N, NE, ..., NW)
    memory=True   -> +2 : last actual displacement (x, y) / speed
                          (= previous position relative to current, negated;
                           zero after a wall contact or at reset)
    guidance=True -> +4 : unit vector toward the first point (2D distance >= `guidance_lookahead_mm`)
                          on the shortest centerline path (x, y),
                          geodesic distance / guidance_distance_scale_mm,
                          local vessel radius / max_ray_mm
    observation_mode='flow' -> +2 : flow vector / speed
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
try:
    from .geometry import VMRGeometry  # imported as a package
except ImportError:
    from geometry import VMRGeometry   # executed directly

ACTION_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW", "DRIFT")
N_ACTIONS = len(ACTION_NAMES)      # maximum; use env.n_actions (8 by default: no DRIFT)
N_FEATURES = 11                    # basic observation; use env.n_features
DIRECTIONS = np.asarray([
    [0, 1], [1, 1], [1, 0], [1, -1],
    [0, -1], [-1, -1], [-1, 0], [-1, 1],
], dtype=np.float64)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)

# scale_mode='radius': multiples of the local radius r_eff (step, rays, lookahead)
# or of the per-model reference radius r_ref (goal, progress scale, time limit).
RADIUS_FACTORS = dict(speed=0.5, ray_range=2.5, ray_step=0.25, lookahead=1.25,
                      goal=0.875, progress_scale=2.5, r_eff_clip=(0.5, 2.0))
LOG_DISTANCE_SCALE = 6.0   # distance feature = log1p(d / r_ref) / 6  (~1 for d = 400 r_ref)


@dataclass(frozen=True)
class NavigationTask:
    model_id: str
    target_node: int
    start_edge_id: int
    start_s_mm: float
    start_mode: str


class VMRVesselEnv:
    """One shared action/observation space across one or more VMR models.

    scale_mode='radius' makes the agent scale-invariant across anatomies
    (median radius: aorta ~0.37, cerebral 0050 ~0.10, pulmonary 0082 ~0.20 cm):
    lengths are expressed in units of the vessel radius. With
        r_ref   = per-model median branch radius (>= pixel size), constant per episode
        r_eff   = local centerline radius (>= pixel), clipped to [0.5, 2] x r_ref
    the step length, ray range/resolution and guidance lookahead are multiples
    of r_eff, and the goal radius, progress scale, distance features and the
    episode time limit use r_ref (RADIUS_FACTORS). The factors reproduce the
    absolute settings used on the aortas (r_ref ~ 0.4: step 0.2, rays
    1.0 / 0.1, lookahead 0.5, goal 0.35, progress per 1 unit).
    The observation layout and size are unchanged; only the normalisation
    of target distance (log1p(d / r_ref) / 6, target direction as unit vector),
    rays (/ range) and guidance distance/radius features differ.

    Parameters
    ----------
    model_dirs : path or sequence of paths
        Directories containing the two processed outputs. Sampling of models
        is uniform; one root-to-outlet target is selected per episode.
    start_mode : 'local', 'full', or 'mixed'
        local: start part-way along the target's root-to-outlet path;
        full: always start at inlet; mixed: randomly alternate.
    robot_radius_mm : nonnegative float
        0.0 is the *point robot* baseline; >0 erodes each individual edge.
    speed_mm_per_step : float
        Magnitude of commanded 2D displacement per step. Time is abstract.
    flow_mode : 'none', 'steady', or 'pulsatile'
        If enabled, synthetic graph-based steady flow, NOT VMR CFD data.
    observation_mode : 'basic' or 'flow'
        basic -> 11 features for the existing DQN. flow -> 13 features,
        requiring QNetwork(n_in=13) and ReplayBuffer(n_features=13).
    lidar_mode : 'hybrid', 'topology' or 'edge'
        topology uses exact motion tracing across real junctions; edge is
        conservative/faster but treats the end of an edge like a wall.
    n_actions : 8 or 9
        8 removes DRIFT (useless without flow: it lets the agent idle safely).
    memory : bool
        Append the last actual displacement (2 features).
    guidance : bool
        Append centerline-path guidance (4 features). Assumes a pre-planned
        route (e.g. from pre-operative imaging); RL handles local control.
    oscillation_penalty : float
        Subtracted when the robot moves back (within oscillation_tol_frac*speed)
        onto a position it occupied 2..oscillation_window steps earlier.
        oscillation_window=2 is exactly "back to the state of t-2".
    best_progress_coef : float
        Non-reversible bonus, paid only when the geodesic distance beats its
        best value so far in the episode (discourages back-and-forth loops).
    """
    def __init__(
        self,
        model_dirs: str | Path | Sequence[str | Path],
        *,
        start_mode: str = "local",
        local_distance_mm: tuple[float, float] = (2.0, 12.0),
        mixed_full_probability: float = 0.25,
        robot_radius_mm: float = 0.0,
        speed_mm_per_step: float = 0.25,
        flow_mode: str = "none",
        flow_speed_mm_per_step: float = 0.0,
        pulse_amplitude: float = 0.30,
        pulse_period_steps: float = 40.0,
        motion_noise_mm: float = 0.0,
        observation_mode: str = "basic",
        lidar_mode: str = "hybrid",
        max_ray_mm: float = 2.5,
        ray_step_mm: float = 0.20,
        observation_scale_mm: float = 30.0,
        max_steps: int = 500,
        goal_radius_mm: float = 0.35,
        progress_coef: float = 1.0,
        progress_scale_mm: float = 1.0,
        time_penalty: float = 0.01,
        wall_penalty: float = 0.5,
        goal_bonus: float = 10.0,
        n_actions: int = 8,
        memory: bool = False,
        guidance: bool = False,
        guidance_lookahead_mm: float = 0.5,
        guidance_distance_scale_mm: float = 10.0,
        oscillation_penalty: float = 0.0,
        oscillation_window: int = 2,
        oscillation_tol_frac: float = 0.5,
        best_progress_coef: float = 0.0,
        scale_mode: str = "absolute",
        adaptive_steps_factor: float = 3.0,
        seed: Optional[int] = None,
    ):
        if isinstance(model_dirs, (str, Path)):
            paths = [Path(model_dirs)]
        else:
            paths = [Path(p) for p in model_dirs]
        if not paths:
            raise ValueError("At least one VMR model directory is required")
        if len({p.name for p in paths}) != len(paths):
            raise ValueError("Model folder names must be unique (used as model_id)")
        if start_mode not in {"local", "full", "mixed"}:
            raise ValueError("start_mode must be local, full or mixed")
        if flow_mode not in {"none", "steady", "pulsatile"}:
            raise ValueError("flow_mode must be none, steady or pulsatile")
        if observation_mode not in {"basic", "flow"}:
            raise ValueError("observation_mode must be basic or flow")
        if lidar_mode not in {"hybrid", "topology", "edge"}:
            raise ValueError("lidar_mode must be hybrid, topology or edge")
        if (speed_mm_per_step <= 0 or max_steps <= 0 or max_ray_mm <= 0
                or ray_step_mm <= 0 or observation_scale_mm <= 0
                or progress_scale_mm <= 0 or goal_radius_mm <= 0):
            raise ValueError("Speed, budgets and distance scales must be positive")
        if robot_radius_mm < 0 or motion_noise_mm < 0 or flow_speed_mm_per_step < 0:
            raise ValueError("Radius, noise and flow speed must be nonnegative")
        if not (0 <= mixed_full_probability <= 1):
            raise ValueError("mixed_full_probability must be in [0,1]")
        if local_distance_mm[0] <= 0 or local_distance_mm[1] < local_distance_mm[0]:
            raise ValueError("Invalid local_distance_mm interval")
        if not (0 <= pulse_amplitude < 1) or pulse_period_steps <= 0:
            raise ValueError("Invalid pulsatile parameters")
        if n_actions not in (8, 9):
            raise ValueError("n_actions must be 8 (no DRIFT) or 9 (with DRIFT)")
        if oscillation_window < 2 or oscillation_penalty < 0 or oscillation_tol_frac <= 0:
            raise ValueError("oscillation_window >= 2, penalty >= 0, tol_frac > 0 required")
        if guidance_lookahead_mm <= 0 or guidance_distance_scale_mm <= 0 or best_progress_coef < 0:
            raise ValueError("Invalid guidance / best-progress parameters")
        if scale_mode not in {"absolute", "radius"} or adaptive_steps_factor <= 0:
            raise ValueError("scale_mode must be 'absolute' or 'radius'; adaptive_steps_factor > 0")

        self.geometries = {p.name: VMRGeometry(p) for p in paths}
        self.model_ids = tuple(self.geometries)
        self.start_mode = start_mode
        self.local_distance_mm = tuple(map(float, local_distance_mm))
        self.mixed_full_probability = float(mixed_full_probability)
        self.robot_radius_mm = float(robot_radius_mm)
        self.speed = float(speed_mm_per_step)
        self.flow_mode = flow_mode
        self.flow_speed_mm_per_step = float(flow_speed_mm_per_step)
        self.pulse_amplitude = float(pulse_amplitude)
        self.pulse_period_steps = float(pulse_period_steps)
        self.motion_noise_mm = float(motion_noise_mm)
        self.observation_mode = observation_mode
        self.n_actions = int(n_actions)
        self.memory = bool(memory)
        self.guidance = bool(guidance)
        self.guidance_lookahead_mm = float(guidance_lookahead_mm)
        self.guidance_distance_scale_mm = float(guidance_distance_scale_mm)
        self.oscillation_penalty = float(oscillation_penalty)
        self.oscillation_window = int(oscillation_window)
        self.oscillation_tol_frac = float(oscillation_tol_frac)
        self.best_progress_coef = float(best_progress_coef)
        # Indices of 2D vectors / rays inside the observation (for symmetry augmentation).
        vectors, i = [0], 11
        if self.memory:
            vectors.append(i); i += 2
        if self.guidance:
            vectors.append(i); i += 4
        if observation_mode == "flow":
            vectors.append(i); i += 2
        self.n_features = i
        self.obs_layout = {"vector_starts": tuple(vectors), "rays": (3, 11)}
        self._incident = {}
        self.lidar_mode = lidar_mode
        self.max_ray_mm = float(max_ray_mm)
        self.max_ray = self.max_ray_mm  # ToyVesselEnv-compatible attribute
        self.ray_step_mm = float(ray_step_mm)
        self.observation_scale_mm = float(observation_scale_mm)
        self.max_steps = int(max_steps)
        self.target_radius = float(goal_radius_mm)
        self.progress_coef = float(progress_coef)
        self.progress_scale_mm = float(progress_scale_mm)
        self.time_penalty = float(time_penalty)
        self.wall_penalty = float(wall_penalty)
        self.goal_bonus = float(goal_bonus)
        # Scale-invariant mode (see RADIUS_FACTORS). In 'absolute' mode these
        # attributes keep their constant values and nothing below changes them.
        self.scale_mode = scale_mode
        self.adaptive_steps_factor = float(adaptive_steps_factor)
        self.episode_max_steps = self.max_steps
        self.r_ref = None
        self._r_local = None
        self.rng = np.random.default_rng(seed)
        self._flow_fraction = {}
        if flow_mode != "none":
            for name, geo in self.geometries.items():
                self._flow_fraction[name] = self._calculate_flow_fractions(geo)
        self._has_reset = False
        self.reset()

    @staticmethod
    def _calculate_flow_fractions(geo: VMRGeometry) -> np.ndarray:
        """Relative flow from a unit-pressure resistive tree, not measured CFD."""
        n = len(geo.nodes)
        resistances = []
        for edge in geo.edges:
            p = np.asarray(edge["points_3d_mm"], dtype=float)
            r = np.asarray(edge["radii_mm"], dtype=float)
            ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
            rmid = np.maximum(0.5 * (r[:-1] + r[1:]), 1e-4)
            resistances.append(float(np.sum(ds / rmid ** 4)))
        R = np.maximum(resistances, 1e-10)
        A = np.zeros((n, n), dtype=float)
        for e, resistance in zip(geo.edges, R):
            i, j = int(e["source_node"]), int(e["target_node"])
            c = 1.0 / resistance
            A[i, i] += c; A[j, j] += c
            A[i, j] -= c; A[j, i] -= c
        root = int(geo.graph["root_node"])
        fixed = {root: 1.0, **{int(leaf): 0.0 for leaf in geo.graph["outlet_nodes"]}}
        unknown = [k for k in range(n) if k not in fixed]
        pressures = np.zeros(n, dtype=float)
        for k, v in fixed.items():
            pressures[k] = v
        if unknown:
            pressures[unknown] = np.linalg.solve(A[np.ix_(unknown, unknown)],
                                                  -A[np.ix_(unknown, list(fixed))] @ pressures[list(fixed)])
        flow = np.array([(pressures[int(e["source_node"])]-
                          pressures[int(e["target_node"])])/r
                         for e, r in zip(geo.edges, R)])
        inlet_flow = sum(flow[i] for i, edge in enumerate(geo.edges)
                         if edge["source_node"] == root)
        if inlet_flow <= 0 or np.any(flow < -1e-8):
            raise ValueError("Graph is unsuitable for synthetic steady flow")
        return flow / inlet_flow

    @staticmethod
    def _root_path_edges(geo: VMRGeometry, leaf: int) -> list[int]:
        root = int(geo.graph["root_node"])
        edge_by_target = {int(e["target_node"]): int(e["id"]) for e in geo.edges}
        result = []
        cur = int(leaf)
        while cur != root:
            if cur not in edge_by_target:
                raise ValueError(f"Outlet {leaf} is not reachable from root {root}")
            i = edge_by_target[cur]
            result.append(i)
            cur = int(geo.edges[i]["source_node"])
        return result[::-1]

    def _select_start(self, geo: VMRGeometry, target_node: int, mode: str,
                      start_distance_mm: Optional[float] = None) -> tuple[int, float]:
        path = self._root_path_edges(geo, target_node)
        if not path:
            raise ValueError("Target must be an outlet different from the root")
        lengths = np.array([geo.edge_data[i]["length"] for i in path], dtype=float)
        total = float(lengths.sum())
        if mode == "full":
            return path[0], 0.0
        if start_distance_mm is None:
            low = min(self.local_distance_mm[0], total)
            high = min(self.local_distance_mm[1], total)
            backward = float(self.rng.uniform(low, max(low, high)))
        else:
            backward = float(start_distance_mm)
            # Rounding tolerance: a distance capped at the route length (summed in
            # a different order) can exceed it in the last digit.
            if total < backward <= total + 1e-6 * max(1.0, total):
                backward = total
            if not 0 <= backward <= total:
                raise ValueError(f"start_distance_mm must be between 0 and {total:.2f} for this task")
        from_root = max(0.0, total - backward)
        for edge_id, length in zip(path, lengths):
            if from_root <= length:
                return edge_id, float(from_root)
            from_root -= length
        return path[-1], float(lengths[-1])

    def _xy_at_s(self, edge_id: int, s_mm: float) -> np.ndarray:
        data = self.geometry.edge_data[edge_id]
        s = float(np.clip(s_mm, 0, data["length"]))
        return np.array([np.interp(s, data["s"], data["xy"][:, k]) for k in range(2)])

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset to a valid scenario; use options for reproducible evaluation.

        options: model_id, target_node, start_mode ('local'/'full'),
                 start_distance_mm (distance backward from target along root path).
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = {} if options is None else dict(options)
        model_id = options.get("model_id")
        if model_id is None:
            model_id = str(self.rng.choice(self.model_ids))
        if model_id not in self.geometries:
            raise ValueError(f"Unknown model_id {model_id!r}; available: {self.model_ids}")
        self.model_id = model_id
        self.geometry = self.geometries[model_id]
        self.grid = self.geometry.lumen_mask.astype(np.uint8)  # visualization ONLY
        self.H, self.W = self.grid.shape
        self.diag = np.hypot(self.H, self.W) * self.geometry.pixel_mm
        self.vessel_width = float(2.0 * np.median([np.median(x["r"]) for x in self.geometry.edge_data]))
        if self.scale_mode == "radius":
            self.r_ref = max(0.5 * self.vessel_width, self.geometry.pixel_mm)
            self.target_radius = RADIUS_FACTORS["goal"] * self.r_ref
            self.progress_scale_mm = RADIUS_FACTORS["progress_scale"] * self.r_ref
        outlets = list(map(int, self.geometry.graph["outlet_nodes"]))
        target_node = options.get("target_node")
        if target_node is None:
            target_node = int(self.rng.choice(outlets))
        if target_node not in outlets:
            raise ValueError(f"Target node {target_node} is not an outlet: {outlets}")
        mode = options.get("start_mode", self.start_mode)
        if mode == "mixed":
            mode = "full" if self.rng.random() < self.mixed_full_probability else "local"
        if mode not in {"local", "full"}:
            raise ValueError(f"Unknown start mode: {mode}")
        edge_id, s = self._select_start(self.geometry, int(target_node), mode,
                                        options.get("start_distance_mm"))
        xy = self._xy_at_s(edge_id, s)
        # Some voxelized narrow segments cannot admit the selected robot radius.
        # Do NOT move the robot to a different branch silently.
        localized = self.geometry.edge_candidates(edge_id, xy, prev_s=s,
                  robot_radius_mm=self.robot_radius_mm, window_mm=max(.20, 2*self.geometry.pixel_mm))
        if localized is None:
            raise ValueError(f"Start not navigable for robot radius {self.robot_radius_mm:g}: "
                             f"model={model_id}, edge={edge_id}, s={s:.2f} mm. "
                             "Use radius=0 initially or filter tasks by feasibility.")
        self.target_node = int(target_node)
        self.target = np.asarray(self.geometry.nodes[target_node]["xy_2d_mm"], dtype=float)
        self.pos = xy
        self.edge_id = int(edge_id)
        self.s_3d_mm = float(localized[0])
        self.start = xy.copy()
        self.t = 0
        self.n_contacts = 0
        self.path_length_mm = 0.0
        self.total_reward = 0.0
        self.n_oscillations = 0
        self.last_move = np.zeros(2, dtype=float)
        self.last_move_norm = np.zeros(2, dtype=float)   # last displacement / its step length
        self._pos_history = deque([xy.copy()], maxlen=self.oscillation_window)
        self.done = False
        self._has_reset = True
        self.initial_distance_mm = self.geodesic(self.pos)
        self.best_d = self.initial_distance_mm
        self._update_scale()
        if self.scale_mode == "radius":
            # Thinner vessels need more (smaller) steps for the same route.
            min_steps = self.initial_distance_mm / (RADIUS_FACTORS["speed"] * self.r_ref)
            self.episode_max_steps = max(self.max_steps,
                                         int(np.ceil(self.adaptive_steps_factor * min_steps)))
        else:
            self.episode_max_steps = self.max_steps
        self.current_task = NavigationTask(model_id, self.target_node, edge_id, s, mode)
        info = self._info(False, False, "reset")
        return self._get_obs(), info

    def _flow_vector(self) -> np.ndarray:
        if self.flow_mode == "none" or self.flow_speed_mm_per_step == 0:
            return np.zeros(2, dtype=float)
        geo = self.geometry
        data = geo.edge_data[self.edge_id]
        idx = int(np.argmin(np.abs(data["s"] - self.s_3d_mm)))
        prev = max(0, idx - 2)
        nxt = min(len(data["s"]) - 1, idx + 2)
        tangent = data["xy"][nxt] - data["xy"][prev]
        tangent /= max(np.linalg.norm(tangent), 1e-12)
        root = int(geo.graph["root_node"])
        root_edges = [e["id"] for e in geo.edges if e["source_node"] == root]
        reference_r = float(np.mean(geo.edge_data[root_edges[0]]["r"]))
        radius = float(np.interp(self.s_3d_mm, data["s"], data["r"]))
        relative_speed = self._flow_fraction[self.model_id][self.edge_id] * (reference_r / max(radius, .05)) ** 2
        pulse = (1.0 + self.pulse_amplitude * np.sin(2*np.pi*self.t/self.pulse_period_steps)) if self.flow_mode == "pulsatile" else 1.0
        return tangent * self.flow_speed_mm_per_step * relative_speed * pulse

    def _update_scale(self):
        """scale_mode='radius': rescale step, rays and lookahead to the local radius."""
        if self.scale_mode != "radius":
            return
        data = self.geometry.edge_data[self.edge_id]
        self._r_local = float(np.interp(self.s_3d_mm, data["s"], data["r"]))
        lo, hi = RADIUS_FACTORS["r_eff_clip"]
        r_eff = float(np.clip(max(self._r_local, self.geometry.pixel_mm), lo * self.r_ref, hi * self.r_ref))
        self.speed = RADIUS_FACTORS["speed"] * r_eff
        self.max_ray_mm = self.max_ray = RADIUS_FACTORS["ray_range"] * r_eff
        self.ray_step_mm = RADIUS_FACTORS["ray_step"] * r_eff
        self.guidance_lookahead_mm = RADIUS_FACTORS["lookahead"] * r_eff

    def action_move(self, action: int) -> np.ndarray:
        if not 0 <= int(action) < self.n_actions:
            raise ValueError(f"Action must be integer between 0 and {self.n_actions-1}")
        commanded = self.speed * DIRECTIONS[int(action)] if int(action) < 8 else np.zeros(2)
        return commanded + self._flow_vector()

    def is_free(self, x: float, y: float) -> bool:
        """Edge-specific occupancy for the CURRENT branch, not the global mask."""
        return bool(self.geometry.free_on_edge(self.edge_id, (x, y), self.robot_radius_mm))

    def path_is_free(self, pos, move) -> bool:
        """Compatible with ToyVesselEnv; assumes pos == current robot position."""
        if np.linalg.norm(np.asarray(pos) - self.pos) > 1e-7:
            raise ValueError("path_is_free must start at the current robot position")
        result = self.geometry.trace_segment(
            self.pos, self.pos + np.asarray(move), self.edge_id, self.s_3d_mm,
            robot_radius_mm=self.robot_radius_mm)
        return bool(result.allowed)

    def geodesic(self, pos=None) -> float:
        """3D centerline graph distance to target; NOT shortest collision-free 2D path."""
        if pos is not None and np.linalg.norm(np.asarray(pos) - self.pos) > 1e-7:
            raise ValueError("geodesic() is defined for the current topological state only")
        return float(self.geometry.graph_distance_mm(self.edge_id, self.s_3d_mm, self.target_node))

    def _cast_ray(self, origin, direction) -> float:
        """Distance to a topology-consistent wall/obstacle, in millimetres.

        'edge' mode cannot see around junctions (conservative but faster).
        'topology' mode simulates tiny motion segments through actual gates.
        'hybrid' switches to exact traces only near a genuine graph node.
        """
        mode = self.lidar_mode
        if mode == "hybrid":
            # Conservative edge-only casts far from junctions, exact casts
            # near their 3D arc endpoints. Never use the global union mask.
            mode = "edge"
            e = self.geometry.edges[self.edge_id]
            length = self.geometry.edge_data[self.edge_id]["length"]
            endpoints = ((int(e["source_node"]), self.s_3d_mm),
                         (int(e["target_node"]), length-self.s_3d_mm))
            for node, arc_dist in endpoints:
                if (arc_dist < self.max_ray_mm + self.geometry.gate_radius[node] and
                    np.linalg.norm(self.pos-self.geometry.node_xy[node]) < self.max_ray_mm + self.geometry.gate_radius[node]):
                    mode = "topology"
                    break
        ray_pos = np.asarray(origin, dtype=float).copy()
        edge = self.edge_id
        s = self.s_3d_mm
        distance = 0.0
        while distance + 1e-9 < self.max_ray_mm:
            ds = min(self.ray_step_mm, self.max_ray_mm - distance)
            p2 = ray_pos + ds * direction
            if mode == "edge":
                if not self.geometry.free_on_edge(edge, p2, self.robot_radius_mm):
                    break
            else:
                traced = self.geometry.trace_segment(ray_pos, p2, edge, s,
                                  robot_radius_mm=self.robot_radius_mm)
                if not traced.allowed:
                    break
                edge, s = traced.edge_id, traced.s_3d_mm
            ray_pos = p2
            distance += ds
        return distance

    def _incident_edges(self) -> list[list[int]]:
        """Edges touching each node of the current geometry (cached per model)."""
        if self.model_id not in self._incident:
            inc = [[] for _ in self.geometry.nodes]
            for e in self.geometry.edges:
                inc[int(e["source_node"])].append(int(e["id"]))
                inc[int(e["target_node"])].append(int(e["id"]))
            self._incident[self.model_id] = inc
        return self._incident[self.model_id]

    def _lookahead_xy(self, step_mm: float = 0.05, max_walk_mm: float = 8.0) -> np.ndarray:
        """First point of the shortest graph path whose 2D distance to the robot
        reaches `guidance_lookahead_mm`.

        The criterion is 2D on purpose: a branch nearly orthogonal to the
        projection plane has a long 3D arc but a tiny 2D footprint, and a fixed
        3D lookahead would then point less than one step away (oscillations).
        """
        geo = self.geometry
        d = geo._distances_from_node(self.target_node)
        incident = self._incident_edges()
        e, s, walked = self.edge_id, self.s_3d_mm, 0.0
        for _ in range(64):  # junctions crossed
            edge = geo.edges[e]
            data = geo.edge_data[e]
            length = data["length"]
            src, tgt = int(edge["source_node"]), int(edge["target_node"])
            forward = (length - s + d[tgt]) <= (s + d[src])
            node = tgt if forward else src
            end_s = length if forward else 0.0
            span = abs(end_s - s)
            if span > 1e-9:
                n = max(1, int(np.ceil(span / step_mm)))
                ss = np.linspace(s, end_s, n + 1)[1:]
                xy = np.column_stack([np.interp(ss, data["s"], data["xy"][:, k]) for k in range(2)])
                far = np.linalg.norm(xy - self.pos, axis=1) >= self.guidance_lookahead_mm
                too_long = walked + np.abs(ss - s) >= max_walk_mm
                hit = np.flatnonzero(far | too_long)
                if hit.size:
                    return xy[hit[0]]
                walked += span
            if node == self.target_node:
                return self._xy_at_s(e, end_s)
            best, nxt = np.inf, None
            for j in incident[node]:
                if j == e:
                    continue
                other_edge = geo.edges[j]
                other = int(other_edge["target_node"] if int(other_edge["source_node"]) == node
                            else other_edge["source_node"])
                cost = geo.edge_data[j]["length"] + d[other]
                if cost < best:
                    best, nxt = cost, j
            if nxt is None:  # dead end that is not the target
                return np.asarray(geo.node_xy[node], dtype=float)
            e = nxt
            s = 0.0 if int(geo.edges[nxt]["source_node"]) == node else geo.edge_data[nxt]["length"]
        return self._xy_at_s(e, s)

    def _guidance_features(self) -> list[float]:
        vec = self._lookahead_xy() - self.pos
        norm = np.linalg.norm(vec)
        unit = vec / norm if norm > 1e-9 else np.zeros(2)
        data = self.geometry.edge_data[self.edge_id]
        radius = float(np.interp(self.s_3d_mm, data["s"], data["r"]))
        if self.scale_mode == "radius":
            return [float(unit[0]), float(unit[1]),
                    float(np.log1p(self.geodesic() / self.r_ref) / LOG_DISTANCE_SCALE),
                    float(np.clip(radius / self.r_ref, 0.0, 5.0))]
        return [float(unit[0]), float(unit[1]),
                self.geodesic() / self.guidance_distance_scale_mm,
                radius / self.max_ray_mm]

    def _get_obs(self):
        if self.scale_mode == "radius":
            delta = self.target - self.pos
            d = float(np.linalg.norm(delta))
            unit = delta / d if d > 1e-9 else np.zeros(2)
            rel = unit
            euclidean = float(np.log1p(d / self.r_ref) / LOG_DISTANCE_SCALE)
        else:
            rel = (self.target - self.pos) / self.observation_scale_mm
            euclidean = np.linalg.norm(self.target - self.pos) / self.observation_scale_mm
        rays = np.array([self._cast_ray(self.pos, direction) / self.max_ray_mm
                         for direction in DIRECTIONS], dtype=np.float64)
        observation = [rel[0], rel[1], euclidean, *rays]
        if self.memory:
            observation.extend(self.last_move_norm.tolist())
        if self.guidance:
            observation.extend(self._guidance_features())
        if self.observation_mode == "flow":
            observation.extend((self._flow_vector() / max(self.speed, 1e-8)).tolist())
        return np.asarray(observation, dtype=np.float32)

    def _reached(self) -> bool:
        return (self.geodesic() <= self.target_radius and
                np.linalg.norm(self.pos - self.target) <= self.target_radius + self.geometry.pixel_mm)

    def _info(self, reached: bool, contact: bool, reason: str) -> dict:
        return {
            "reached": bool(reached), "contact": bool(contact),
            "n_contacts": int(self.n_contacts), "collision_reason": reason if contact else "",
            "n_oscillations": int(getattr(self, "n_oscillations", 0)),
            "geodesic": float(self.geodesic()), "geodesic_mm": float(self.geodesic()),
            "position_mm": self.pos.copy(), "edge_id": self.edge_id,
            "s_3d_mm": float(self.s_3d_mm), "model_id": self.model_id,
            "target_node": int(self.target_node), "step": int(self.t),
            "path_length_mm": float(self.path_length_mm),
            "start_mode": self.current_task.start_mode if hasattr(self, "current_task") else "reset",
        }

    def step(self, action: int):
        if not self._has_reset or self.done:
            raise RuntimeError("Episode is finished or uninitialized: call reset()")
        old_d = self.geodesic()
        move = self.action_move(int(action))
        if self.motion_noise_mm:
            move += self.rng.normal(0.0, self.motion_noise_mm, size=2)
        proposed = self.pos + move
        traced = self.geometry.trace_segment(self.pos, proposed, self.edge_id, self.s_3d_mm,
                                             robot_radius_mm=self.robot_radius_mm)
        contact = not traced.allowed
        self.t += 1
        oscillation = False
        if contact:
            self.n_contacts += 1
            self.last_move = np.zeros(2, dtype=float)
            self.last_move_norm = np.zeros(2, dtype=float)
        else:
            # Back onto a position of t-2 .. t-window (history[-1] is t-1).
            tol = self.oscillation_tol_frac * self.speed
            oscillation = any(np.linalg.norm(proposed - p) <= tol
                              for p in list(self._pos_history)[:-1])
            self.last_move = proposed - self.pos
            self.last_move_norm = self.last_move / self.speed
            self.pos = proposed
            self.edge_id = traced.edge_id
            self.s_3d_mm = traced.s_3d_mm
            self.path_length_mm += float(np.linalg.norm(move))
        self._pos_history.append(self.pos.copy())
        new_d = self.geodesic()
        progress = (old_d - new_d) / self.progress_scale_mm
        reward = self.progress_coef * progress - self.time_penalty
        if contact:
            reward -= self.wall_penalty
        if oscillation:
            self.n_oscillations += 1
            reward -= self.oscillation_penalty
        if new_d < self.best_d:
            reward += self.best_progress_coef * (self.best_d - new_d) / self.progress_scale_mm
            self.best_d = new_d
        reached = self._reached()
        if reached:
            reward += self.goal_bonus
        terminated = bool(reached)
        truncated = bool(not terminated and self.t >= self.episode_max_steps)
        self.done = terminated or truncated
        self.total_reward += float(reward)
        self._update_scale()   # radius mode: step/rays/lookahead for the NEW position
        info = self._info(reached, contact, traced.reason)
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self, ax=None, show_centerlines: bool = True):
        """Return (fig, ax), useful for debugging and saving trajectory figures."""
        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 8))
        else:
            fig = ax.figure
        geo = self.geometry
        r, c = geo.lumen_mask.shape
        px = geo.pixel_mm
        xmin, ymax = geo.xy_origin
        ax.imshow(geo.lumen_mask, origin="upper", extent=(xmin-px/2, xmin+(c-.5)*px,
                  ymax-(r-.5)*px, ymax+px/2), cmap="Greys", alpha=.35)
        if show_centerlines:
            for edge in geo.edges:
                xy = np.asarray(edge["points_2d_mm"])
                ax.plot(xy[:, 0], xy[:, 1], lw=.9, alpha=.7)
        ax.plot(*self.start, "o", markersize=7, color="tab:green", label="start")
        ax.plot(*self.target, "*", markersize=12, color="tab:red", label="target")
        ax.plot(*self.pos, "o", markersize=6, color="tab:blue", label="robot")
        ax.set_aspect("equal")
        ax.set_title(f"VMR {self.model_id}: edge {self.edge_id} -> node {self.target_node}")
        ax.set_xlabel("x (projected mm)")
        ax.set_ylabel("y (projected mm)")
        ax.legend(loc="best")
        return fig, ax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", help="Model folders containing artery_map.npz and artery_graph.json")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lidar-mode", choices=("hybrid", "topology", "edge"), default="hybrid")
    args = parser.parse_args()
    env = VMRVesselEnv(args.folders, seed=args.seed, lidar_mode=args.lidar_mode,
                       max_steps=args.steps)
    agent_rng = np.random.default_rng(args.seed + 123)
    for i in range(args.episodes):
        obs, info = env.reset(seed=args.seed + i)
        score = 0.0
        done = False
        while not done:
            a = int(agent_rng.integers(env.n_actions))
            obs, r, terminated, truncated, info = env.step(a)
            score += r
            done = terminated or truncated
        print(f"ep={i:02d} model={info['model_id']} target={info['target_node']} "
              f"success={info['reached']} steps={env.t} contact={env.n_contacts} "
              f"remaining={info['geodesic_mm']:.2f}mm return={score:.2f}")


if __name__ == "__main__":
    main()
