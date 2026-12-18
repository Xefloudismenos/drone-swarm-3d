"""CLI entry point for interactive 3D swarm visualization, mixed-reality flight, and pre-flight verification."""

import argparse
import json
import math
import socket
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import config
from drone_hal import SimDroneHAL
from models import Obstacle3D
from world import build_scenario


def _draw_box_3d(ax, obs: Obstacle3D, color: str = "slategray", alpha: float = 0.28) -> None:
    x0, y0, z0 = obs.x_min, obs.y_min, obs.z_min
    x1, y1, z1 = obs.x_max, obs.y_max, obs.z_max
    verts = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    ax.add_collection3d(Poly3DCollection(verts, facecolors=color, linewidths=0.8, edgecolors="k", alpha=alpha))


def _broadcast_udp(sock: socket.socket, agents) -> None:
    if not config.UDP_ENABLED:
        return
    payload = {
        "t": round(time.time(), 3),
        "robots": [
            {
                "id": a.id,
                "real": a.is_real,
                "x": round(float(a.pos_est[0]), 4),
                "y": round(float(a.pos_est[1]), 4),
                "z": round(float(a.pos_est[2]), 4),
                "yaw": round(float(a.yaw_est), 4),
                "vx": round(float(a.vel_cmd[0]), 3),
                "vy": round(float(a.vel_cmd[1]), 3),
                "vz": round(float(a.vel_cmd[2]), 3),
                "feasible": bool(a.last_feasible),
            }
            for a in agents
        ],
    }
    try:
        sock.sendto(json.dumps(payload).encode("utf-8"), (config.UDP_IP, config.UDP_PORT))
    except OSError:
        pass


def step_swarm(agents, obstacles, bounds, dt: float, controller: str, uncertainty_mode: str) -> None:
    """Advance physics for simulated agents and run one distributed control step for all agents."""
    for a in agents:
        if isinstance(a.hal, SimDroneHAL):
            others = [b.hal.pos_true for b in agents if b.id != a.id and isinstance(b.hal, SimDroneHAL)]
            a.hal.step_physics(dt, others)

    snapshots = [(a.id, a.pos_est.copy(), a.P_xyz.copy()) for a in agents]
    for a in agents:
        neighbors = [(p, P) for aid, p, P in snapshots if aid != a.id]
        a.compute_and_step(neighbors, obstacles, bounds, dt, controller, uncertainty_mode)


def run_interactive(scenario: str, mode: str, controller: str, uncertainty_mode: str) -> None:
    agents, obstacles, bounds = build_scenario(scenario, mode)
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    state = {
        "controller": controller,
        "uncertainty": uncertainty_mode,
        "stopped": False,
        "step": 0,
        "last_t": time.perf_counter(),
    }

    try:
        for a in agents:
            a.hal.connect_and_takeoff(z_ref=float(a.pos_est[2]))

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title("3D Multi-Drone Swarm (SPACE/ESC = Emergency Land)")

        def on_key(event):
            if event.key in (" ", "escape"):
                print("\n[KILL-SWITCH] Emergency hover & land triggered.")
                state["stopped"] = True
                for a in agents:
                    a.hal.emergency_land()
            elif event.key == "c":
                state["controller"] = "U-BVC" if state["controller"] == "CBF-QP" else "CBF-QP"
            elif event.key == "u":
                state["uncertainty"] = "ISOTROPIC" if state["uncertainty"] == "DIRECTIONAL" else "DIRECTIONAL"

        fig.canvas.mpl_connect("key_press_event", on_key)

        def update(_frame):
            if state["stopped"]:
                return
            now = time.perf_counter()
            dt = config.DT if mode == "SIM" else float(np.clip(now - state["last_t"], 0.02, 0.12))
            state["last_t"] = now
            state["step"] += 1

            step_swarm(agents, obstacles, bounds, dt, state["controller"], state["uncertainty"])
            _broadcast_udp(udp_sock, agents)

            ax.cla()
            ax.set_xlim(bounds[0], bounds[1])
            ax.set_ylim(bounds[2], bounds[3])
            ax.set_zlim(0.0, bounds[5])
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")

            # Ground-effect lower bound plane (z_min)
            xx, yy = np.meshgrid([bounds[0], bounds[1]], [bounds[2], bounds[3]])
            ax.plot_surface(xx, yy, np.full_like(xx, bounds[4]), color="khaki", alpha=0.12)

            for obs in obstacles:
                _draw_box_3d(ax, obs)

            min_ell_ratio = 999.0
            for i, a in enumerate(agents):
                p_est = a.pos_est
                g = a.goal.as_array()
                tr = np.array(a.trail)
                ax.plot(tr[:, 0], tr[:, 1], tr[:, 2], color=a.color, linewidth=1.6, alpha=0.8)
                ax.scatter([g[0]], [g[1]], [g[2]], color=a.color, marker="*", s=110)

                label = f"D{a.id} ({'REAL' if a.is_real else 'SIM'})"
                if isinstance(a.hal, SimDroneHAL):
                    p_true = a.hal.pos_true
                    ax.scatter([p_true[0]], [p_true[1]], [p_true[2]], color=a.color, s=75, label=label)
                else:
                    ax.scatter([p_est[0]], [p_est[1]], [p_est[2]], color=a.color, s=90, label=label)

                # Vertical drop-line to floor for 3D depth perception
                ax.plot(
                    [p_est[0], p_est[0]],
                    [p_est[1], p_est[1]],
                    [0.0, p_est[2]],
                    color=a.color,
                    linestyle=":",
                    linewidth=0.9,
                    alpha=0.5,
                )

                for j in range(i + 1, len(agents)):
                    dp = a.pos_est - agents[j].pos_est
                    ell = math.sqrt(
                        (dp[0] ** 2 + dp[1] ** 2) / (config.DOWNWASH_R_XY ** 2)
                        + (dp[2] ** 2) / (config.DOWNWASH_R_Z ** 2)
                    )
                    min_ell_ratio = min(min_ell_ratio, ell)

            t_sim = state["step"] * config.DT
            ax.set_title(
                f"Scenario: {scenario} | {state['controller']} ({state['uncertainty']}) | "
                f"t={t_sim:.1f}s | Min Ellipsoid Ratio={min_ell_ratio:.2f} (>1 safe)\n"
                f"[SPACE/ESC: Emergency Land | C: Controller | U: Uncertainty]"
            )
            ax.legend(loc="upper right", fontsize=8)

        _anim = FuncAnimation(fig, update, interval=int(config.DT * 1000), cache_frame_data=False)
        plt.show()
    finally:
        for a in agents:
            a.hal.emergency_land()
        udp_sock.close()


def run_preflight_verification() -> bool:
    """Run 4 headless pre-flight safety checks before hardware deployment."""
    print("=== Pre-Flight Safety Verification Suite (3D CBF-QP) ===\n")

    # Test 1: Downwash ellipsoid separation during 4-drone diagonal swap
    agents, obs, bounds = build_scenario("downwash_swap", "SIM", latency_ms=60.0)
    for a in agents:
        a.hal.connect_and_takeoff(float(a.pos_est[2]))
    min_ell = 999.0
    for _ in range(360):  # 18 s
        step_swarm(agents, obs, bounds, config.DT, "CBF-QP", "DIRECTIONAL")
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                dp = agents[i].hal.pos_true - agents[j].hal.pos_true
                ell = math.sqrt(
                    (dp[0] ** 2 + dp[1] ** 2) / (config.DOWNWASH_R_XY ** 2)
                    + (dp[2] ** 2) / (config.DOWNWASH_R_Z ** 2)
                )
                min_ell = min(min_ell, ell)
    total_dw = sum(a.hal.downwash_events for a in agents)
    avg_goal_dist = float(np.mean([np.linalg.norm(a.hal.pos_true - a.goal.as_array()) for a in agents]))
    ok1 = (total_dw == 0 and min_ell >= 0.85)
    print(
        f"[1] Downwash & Swarm Swap : {'PASS' if ok1 else 'FAIL'} "
        f"(downwash_events={total_dw}, min_ell_ratio={min_ell:.2f}, avg_goal_err={avg_goal_dist:.2f} m)"
    )

    # Test 2: 6-plane geofence containment against out-of-bounds goals
    agents, obs, bounds = build_scenario("geofence_stress", "SIM", latency_ms=60.0)
    for a in agents:
        a.hal.connect_and_takeoff(float(a.pos_est[2]))
    violated = False
    for _ in range(200):  # 10 s
        step_swarm(agents, obs, bounds, config.DT, "CBF-QP", "DIRECTIONAL")
        for a in agents:
            p = a.hal.pos_true
            if not (
                bounds[0] <= p[0] <= bounds[1]
                and bounds[2] <= p[1] <= bounds[3]
                and (bounds[4] - 0.05) <= p[2] <= bounds[5]
            ):
                violated = True
    ok2 = not violated
    print(f"[2] 6-Plane Geofence      : {'PASS' if ok2 else 'FAIL'} (boundary_violation={violated})")

    # Test 3: High command latency (100 ms) through 3D over/under obstacles
    agents, obs, bounds = build_scenario("obstacle_tunnel", "SIM", latency_ms=100.0)
    for a in agents:
        a.hal.connect_and_takeoff(float(a.pos_est[2]))
    obs_hit = False
    max_ekf_err = 0.0
    for _ in range(360):
        step_swarm(agents, obs, bounds, config.DT, "CBF-QP", "DIRECTIONAL")
        for a in agents:
            p = a.hal.pos_true
            max_ekf_err = max(max_ekf_err, float(np.linalg.norm(p - a.pos_est)))
            for o in obs:
                if float(np.linalg.norm(p - o.closest_point(p))) < (config.ROBOT_R * 0.7):
                    obs_hit = True
    ok3 = not obs_hit
    print(
        f"[3] Latency 100ms + 3D Obs: {'PASS' if ok3 else 'FAIL'} "
        f"(collision={obs_hit}, max_EKF_err={max_ekf_err:.3f} m)"
    )

    # Test 4: Watchdog emergency landing on telemetry dropout
    agents, obs, bounds = build_scenario("mixed_reality", "SIM", latency_ms=60.0)
    a0 = agents[0]
    a0.hal.connect_and_takeoff(0.8)
    a0.hal.telemetry_dropout = True
    a0.last_telemetry_time = time.perf_counter() - (config.WATCHDOG_TIMEOUT + 0.1)
    step_swarm(agents, obs, bounds, config.DT, "CBF-QP", "DIRECTIONAL")
    ok4 = a0.watchdog_triggered and a0.hal.landed
    print(
        f"[4] Watchdog & Kill-Switch: {'PASS' if ok4 else 'FAIL'} "
        f"(triggered={a0.watchdog_triggered}, landed={a0.hal.landed})"
    )

    all_passed = ok1 and ok2 and ok3 and ok4
    print(
        "\n"
        + (
            "All pre-flight checks passed."
            if all_passed
            else "One or more checks failed; review safety margins or velocity limits in config.py."
        )
    )
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="3D Multi-Drone Ellipsoidal CBF-QP / U-BVC Simulator & Mixed-Reality Controller"
    )
    parser.add_argument(
        "--scenario",
        default=config.SCENARIO,
        choices=["downwash_swap", "obstacle_tunnel", "geofence_stress", "mixed_reality"],
    )
    parser.add_argument("--mode", default=config.MODE, choices=["SIM", "TELLO_MIXED_REALITY"])
    parser.add_argument("--controller", default=config.CONTROLLER, choices=["CBF-QP", "U-BVC"])
    parser.add_argument("--uncertainty", default=config.UNCERTAINTY_MODE, choices=["DIRECTIONAL", "ISOTROPIC"])
    parser.add_argument("--verify", action="store_true", help="Run the 4 headless pre-flight safety tests")
    args = parser.parse_args()

    if args.verify:
        sys.exit(0 if run_preflight_verification() else 1)
    else:
        run_interactive(args.scenario, args.mode, args.controller, args.uncertainty)
