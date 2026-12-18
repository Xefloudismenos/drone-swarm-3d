"""3D test scenario builders for simulation and mixed-reality swarm runs."""

from typing import List, Tuple
import numpy as np

import config
from drone_hal import BaseDroneHAL, SimDroneHAL, TelloArucoHAL
from models import GoalNode3D, Obstacle3D
from planners import VoxelGrid3D
from robot import DroneAgent

COLORS = ["tab:red", "tab:blue", "tab:green", "tab:orange"]


def build_scenario(
    scenario_name: str = config.SCENARIO,
    mode: str = config.MODE,
    latency_ms: float = config.SIM_LATENCY_MS,
    seed_offset: int = 42,
) -> Tuple[List[DroneAgent], List[Obstacle3D], Tuple[float, float, float, float, float, float]]:
    """Construct agents, obstacles, and flight bounds for a named benchmark scenario."""
    bounds = config.ROOM_BOUNDS
    obstacles: List[Obstacle3D] = []

    if scenario_name == "downwash_swap":
        # Four drones swap diagonals at staggered altitudes to stress downwash ellipsoids
        starts = [
            np.array([0.6, 0.6, 0.70]),
            np.array([2.4, 2.4, 1.30]),
            np.array([0.6, 2.4, 0.90]),
            np.array([2.4, 0.6, 1.15]),
        ]
        goals = [
            GoalNode3D(2.4, 2.4, 1.30),
            GoalNode3D(0.6, 0.6, 0.70),
            GoalNode3D(2.4, 0.6, 1.15),
            GoalNode3D(0.6, 2.4, 0.90),
        ]

    elif scenario_name == "geofence_stress":
        # Deliberately unreachable goals outside walls, ceiling, and ground-effect floor
        starts = [
            np.array([1.5, 1.5, 1.00]),
            np.array([1.0, 2.0, 0.60]),
        ]
        goals = [
            GoalNode3D(4.5, 1.5, 2.80),
            GoalNode3D(-1.0, 2.0, 0.02),
        ]

    elif scenario_name == "mixed_reality":
        # Agent 0 maps to physical Tello in TELLO_MIXED_REALITY mode; Agents 1-3 are simulated
        obstacles = [
            Obstacle3D(1.30, 1.25, 0.00, 1.70, 1.75, 0.95, name="box_center"),
        ]
        starts = [
            np.array([0.6, 1.5, 0.80]),
            np.array([2.4, 1.5, 0.85]),
            np.array([1.5, 0.5, 1.35]),
            np.array([1.5, 2.5, 1.25]),
        ]
        goals = [
            GoalNode3D(2.4, 1.5, 1.35),
            GoalNode3D(0.6, 1.5, 0.80),
            GoalNode3D(1.5, 2.5, 0.95),
            GoalNode3D(1.5, 0.5, 1.35),
        ]

    else:  # "obstacle_tunnel": low table + overhead beam requiring over/under 3D routing
        obstacles = [
            Obstacle3D(1.25, 0.30, 0.00, 1.75, 1.15, 1.15, name="table_low"),
            Obstacle3D(1.25, 1.85, 0.85, 1.75, 2.70, 2.00, name="beam_high"),
        ]
        starts = [
            np.array([0.55, 0.70, 0.75]),
            np.array([0.55, 2.25, 1.30]),
            np.array([2.45, 0.70, 1.45]),
            np.array([2.45, 2.25, 0.70]),
        ]
        goals = [
            GoalNode3D(2.45, 0.70, 0.80),
            GoalNode3D(2.45, 2.25, 0.65),
            GoalNode3D(0.55, 0.70, 1.45),
            GoalNode3D(0.55, 2.25, 1.25),
        ]

    grid = VoxelGrid3D(obstacles, bounds)
    agents: List[DroneAgent] = []

    for i, (s_pos, g_node) in enumerate(zip(starts, goals)):
        is_real = (mode == "TELLO_MIXED_REALITY" and i == 0)
        hal: BaseDroneHAL
        if is_real:
            hal = TelloArucoHAL()
        else:
            hal = SimDroneHAL(init_pos=s_pos, latency_ms=latency_ms, rng_seed=seed_offset + i)

        agent = DroneAgent(
            agent_id=i,
            init_pos=s_pos,
            goal=g_node,
            hal=hal,
            is_real=is_real,
            color=COLORS[i % len(COLORS)],
        )
        # Skip global path clipping during geofence stress test so u_nom pushes against the walls
        if scenario_name != "geofence_stress":
            agent.plan_path(obstacles, bounds, grid=grid)
        agents.append(agent)

    return agents, obstacles, bounds
