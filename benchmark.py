"""Headless quantitative benchmark comparing CBF-QP vs U-BVC and Directional vs Isotropic EKF."""

import argparse
import math
import time
from typing import Dict, List
import numpy as np

import config
from main import step_swarm
from world import build_scenario


def evaluate_run(
    scenario: str,
    controller: str,
    uncertainty: str,
    steps: int = 360,
    latency_ms: float = config.SIM_LATENCY_MS,
    seed_offset: int = 42,
) -> Dict[str, float]:
    agents, obstacles, bounds = build_scenario(
        scenario, mode="SIM", latency_ms=latency_ms, seed_offset=seed_offset
    )
    for a in agents:
        a.hal.connect_and_takeoff(float(a.pos_est[2]))

    min_ell = 999.0
    min_obs_dist = 999.0
    infeasible_steps = 0
    step_times_ms: List[float] = []

    for _ in range(steps):
        t0 = time.perf_counter()
        step_swarm(agents, obstacles, bounds, config.DT, controller, uncertainty)
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        for i, a in enumerate(agents):
            if not a.last_feasible:
                infeasible_steps += 1
            p = a.hal.pos_true
            for obs in obstacles:
                d_obs = float(np.linalg.norm(p - obs.closest_point(p)))
                min_obs_dist = min(min_obs_dist, d_obs)
            for j in range(i + 1, len(agents)):
                dp = p - agents[j].hal.pos_true
                ell = math.sqrt(
                    (dp[0] ** 2 + dp[1] ** 2) / (config.DOWNWASH_R_XY ** 2)
                    + (dp[2] ** 2) / (config.DOWNWASH_R_Z ** 2)
                )
                min_ell = min(min_ell, ell)

    downwash_events = sum(a.hal.downwash_events for a in agents)
    mean_goal_err = float(np.mean([np.linalg.norm(a.hal.pos_true - a.goal.as_array()) for a in agents]))
    max_ekf_err = float(np.max([np.linalg.norm(a.hal.pos_true - a.pos_est) for a in agents]))

    return {
        "min_ell": min_ell,
        "downwash_events": float(downwash_events),
        "min_obs_dist": min_obs_dist if obstacles else float("nan"),
        "mean_goal_err": mean_goal_err,
        "max_ekf_err": max_ekf_err,
        "infeasible_steps": float(infeasible_steps),
        "mean_step_ms": float(np.mean(step_times_ms)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed 3D swarm controller benchmark")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds per configuration")
    parser.add_argument("--steps", type=int, default=360, help="Simulation steps per trial (DT=0.05s)")
    args = parser.parse_args()

    scenarios = ["downwash_swap", "obstacle_tunnel"]
    configs = [
        ("CBF-QP", "DIRECTIONAL"),
        ("CBF-QP", "ISOTROPIC"),
        ("U-BVC", "DIRECTIONAL"),
        ("U-BVC", "ISOTROPIC"),
    ]

    print(f"Running {args.seeds}-seed benchmark ({args.steps} steps @ {int(1/config.DT)} Hz, latency={config.SIM_LATENCY_MS:.0f} ms)\n")
    header = (
        "| Scenario | Controller | Uncertainty | Min Ellipsoid Ratio | Downwash Events | "
        "Min Obs Clear (m) | Mean Goal Err (m) | Infeasible Steps |"
    )
    sep = "|---|---|---|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)

    for sc in scenarios:
        for ctrl, unc in configs:
            runs = [
                evaluate_run(sc, ctrl, unc, steps=args.steps, seed_offset=42 + 10 * s)
                for s in range(args.seeds)
            ]
            min_ell = float(np.min([r["min_ell"] for r in runs]))
            dw = int(np.sum([r["downwash_events"] for r in runs]))
            obs_vals = [r["min_obs_dist"] for r in runs if not math.isnan(r["min_obs_dist"])]
            obs_str = f"{float(np.min(obs_vals)):.3f}" if obs_vals else "N/A"
            goal_err = float(np.mean([r["mean_goal_err"] for r in runs]))
            infeas = float(np.mean([r["infeasible_steps"] for r in runs]))
            print(
                f"| `{sc}` | `{ctrl}` | `{unc}` | {min_ell:.2f} | {dw} | "
                f"{obs_str} | {goal_err:.3f} | {infeas:.1f} |"
            )


if __name__ == "__main__":
    main()
