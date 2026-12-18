# 3D Multi-Drone Swarm Safety Filter (Ellipsoidal CBF-QP & Mixed-Reality HAL)

Decentralized 3D multi-quadrotor navigation, state estimation, and safety-critical control framework in Python, designed for both realistic physics simulation and indoor **Mixed-Reality** deployment with a physical DJI/Ryze Tello drone tracked via an overhead ArUco camera.

![3D Swarm Trajectories](assets/demo_trajectories.png)

## Key Features

- **3D Ellipsoidal CBF-QP with Downwash Avoidance (`geometry.py`)**: Enforces reciprocal inter-agent separation using vertically elongated ellipsoids ($r_z \approx 2.5\,r_{xy}$), static 3D obstacle avoidance, and a 6-plane indoor geofence (including a lower ground-effect margin at $z_{\min} = 0.30\,\text{m}$). Includes braking-distance inflation for actuator lag and command latency, plus a tangential right-hand perturbation to break head-on deadlocks.
- **3D U-BVC Baseline (`geometry.py`)**: Implements 3D Uncertainty-Buffered Voronoi Cells with directional ellipsoidal buffers for direct quantitative comparison against CBF-QP.
- **Anisotropic Joseph-Form EKF (`robot.py`)**: Estimates 4D holonomic state $[x, y, z, \psi]^\top$ by fusing body-frame optical flow/IMU velocity, downward ToF laser altitude ($\sigma_z \ll \sigma_{xy}$), and intermittent overhead ArUco pose updates. Supports both **Directional** ($\sqrt{n^\top P n}$) and **Isotropic** ($\sqrt{\operatorname{tr}(P)}$) uncertainty projection into the QP constraints.
- **3D Voxel A\* Global Planner (`planners.py`)**: 26-connected discrete 3D occupancy search with greedy line-of-sight pruning, enabling over/under routing around 3D obstacles (tables, overhead beams).
- **Hardware Abstraction Layer (`drone_hal.py`)**: Unified `BaseDroneHAL` interface shared by:
  - `SimDroneHAL`: First-order velocity lag ($\tau = 0.20\,\text{s}$), configurable UDP command delay queue, downward aerodynamic disturbance model, and noisy sensor streams.
  - `TelloArucoHAL`: Real-time `djitellopy` RC velocity control paired with threaded OpenCV `DICT_4X4_50` ArUco pose estimation (`SOLVEPNP_IPPE_SQUARE`) and optional camera calibration `.npz` support.
- **Pre-Flight Safety Verification & Watchdog (`main.py`)**: Automated headless verification suite (`--verify`), telemetry timeout watchdog with automatic emergency landing, keyboard kill-switch (`SPACE`/`ESC`), and JSON-over-UDP telemetry broadcast for external ROS 2 bridges.

---

## Architecture

```text
                      +---------------------+
                      |   3D Voxel A*       |  (global waypoints)
                      +----------+----------+
                                 |
                                 v
+----------------+    +---------------------+    +----------------------+
| SimDroneHAL /  |--->| Joseph-Form 4D EKF  |--->|  Nominal Velocity    |
| TelloArucoHAL  |    | (Flow + ToF + ArUco)|    |  Tracker (u_nom)     |
+-------^--------+    +----------+----------+    +----------+-----------+
        |                        | (pos_est, P_xyz)         |
        | body vel + yaw_rate    v                          v
        |             +------------------------------------------+
        +-------------|  3D Safety Filter (CBF-QP or U-BVC)      |
                      |  OSQP / SciPy SLSQP + 6-Plane Geofence   |
                      +------------------------------------------+
```

---

## Mathematical Overview

### 1. Reciprocal Downwash Ellipsoidal CBF
For each neighbor pair $(i, j)$ with relative position $\Delta p = p_i - p_j$ and unit direction $n = \Delta p / \|\Delta p\|$, the combined uncertainty along $n$ is:

$$
\sigma_{\text{dir}} = \sqrt{n^\top (P_i + P_j) n}, \qquad
\sigma_{\text{iso}} = \sqrt{\operatorname{tr}(P_i + P_j)}
$$

Accounting for effective braking distance $d_{\text{brake}} = v_{\max}(\tau_{\text{act}} + \tau_{\text{lat}})$, the inflated ellipsoid matrix $E = \operatorname{diag}(r_{xy}^{-2}, r_{xy}^{-2}, r_z^{-2})$ defines the barrier function:

$$
h_{ij}(p_i, p_j) = \Delta p^\top E \Delta p - 1 \ge 0
$$

Each agent enforces a 50/50 reciprocal half-space constraint inside a 3D Quadratic Program:

$$
\min_{u \in [u_{\min}, u_{\max}]} \; \frac{1}{2} \| u - u_{\text{nom}} \|_2^2 \qquad \text{s.t.} \quad 2 (E \Delta p)^\top u \ge -\frac{\gamma}{2} h_{ij}
$$

If the QP becomes infeasible under extreme disturbance, the filter falls back safely to zero-velocity hover.

---

## Installation

### Simulation Only
```bash
git clone https://github.com/Xefloudismenos/drone-swarm-3d.git
cd drone-swarm-3d
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Real Hardware (DJI Tello + Overhead ArUco Camera)
```bash
pip install -r requirements-hardware.txt
```

---

## Usage

### 1. Run Headless Pre-Flight Verification
Runs 4 automated safety checks (downwash swap, 6-plane geofence stress test, 100 ms latency + 3D obstacles, and telemetry dropout watchdog):
```bash
python main.py --verify
```

Expected output:
```text
=== Pre-Flight Safety Verification Suite (3D CBF-QP) ===

[1] Downwash & Swarm Swap : PASS (downwash_events=0, min_ell_ratio=1.31, avg_goal_err=0.10 m)
[2] 6-Plane Geofence      : PASS (boundary_violation=False)
[3] Latency 100ms + 3D Obs: PASS (collision=False, max_EKF_err=0.078 m)
[4] Watchdog & Kill-Switch: PASS (triggered=True, landed=True)

All pre-flight checks passed.
```

### 2. Interactive 3D Simulation
```bash
python main.py --scenario obstacle_tunnel --controller CBF-QP --uncertainty DIRECTIONAL
python main.py --scenario downwash_swap --controller CBF-QP --uncertainty DIRECTIONAL
python main.py --scenario geofence_stress
```

Interactive keyboard shortcuts:
- `SPACE` / `ESC`: Emergency hover and land (kill-switch)
- `C`: Toggle live between `CBF-QP` and `U-BVC`
- `U`: Toggle live between `DIRECTIONAL` and `ISOTROPIC` uncertainty projection

### 3. Quantitative Controller Benchmark
```bash
python benchmark.py --seeds 5
```

### 4. ArUco Marker Generation & Overhead Camera Calibration Check
```bash
# Generate printable 300 DPI marker (8 cm black square + quiet zone)
python test_aruco_camera.py --generate --out assets/aruco_id0_8cm.png

# Verify detection rate, FPS, and pose jitter with your overhead camera
python test_aruco_camera.py --cam 0 --height 2.4 --size 0.08
```

### 5. Mixed-Reality Flight (1 Real Tello + 3 Virtual Drones)
Connect your machine to the Tello Wi-Fi access point, verify camera tracking with `test_aruco_camera.py`, and launch:
```bash
python main.py --mode TELLO_MIXED_REALITY --scenario mixed_reality
```

---

## Benchmark Results

Measured over 3 random seeds (360 steps @ 20 Hz, 60 ms command latency, $\tau = 0.20\,\text{s}$ actuation lag):

| Scenario | Controller | Uncertainty | Min Ellipsoid Ratio | Downwash Events | Min Obs Clear (m) | Mean Goal Err (m) | Infeasible Steps |
|---|---|---|---:|---:|---:|---:|---:|
| `downwash_swap` | `CBF-QP` | `DIRECTIONAL` | **1.29** | **0** | N/A | **0.083** | **0.0** |
| `downwash_swap` | `CBF-QP` | `ISOTROPIC` | 1.44 | 0 | N/A | 0.186 | 0.0 |
| `downwash_swap` | `U-BVC` | `DIRECTIONAL` | 0.87 | 8 | N/A | 0.059 | 0.0 |
| `downwash_swap` | `U-BVC` | `ISOTROPIC` | 1.04 | 0 | N/A | 0.064 | 14.7 |
| `obstacle_tunnel` | `CBF-QP` | `DIRECTIONAL` | **1.59** | **0** | **0.272** | **0.067** | **0.0** |
| `obstacle_tunnel` | `CBF-QP` | `ISOTROPIC` | 1.65 | 0 | 0.293 | 0.067 | 0.0 |
| `obstacle_tunnel` | `U-BVC` | `DIRECTIONAL` | 1.13 | 0 | 0.249 | 0.071 | 0.0 |
| `obstacle_tunnel` | `U-BVC` | `ISOTROPIC` | 1.27 | 0 | 0.289 | 0.066 | 0.0 |

**Key takeaway:** Under realistic actuation lag and Wi-Fi latency, `CBF-QP` with **Directional** uncertainty maintains zero downwash violations and zero QP infeasibilities while avoiding the excessive conservatism of `ISOTROPIC` bounds (2.2x lower goal error on `downwash_swap`).

---

## Project Structure

```text
drone_swarm_3d/
├── config.py                  # Physical limits, noise matrices, and hardware settings (SI)
├── models.py                  # 3D obstacle, goal, and telemetry dataclasses
├── geometry.py                # 3D ellipsoidal CBF-QP, U-BVC, and 6-plane geofence
├── planners.py                # 26-connected 3D Voxel A* with line-of-sight smoothing
├── drone_hal.py               # SimDroneHAL and TelloArucoHAL hardware abstraction layer
├── robot.py                   # DroneAgent: Joseph-form EKF, tracker, safety filter, watchdog
├── world.py                   # 3D scenario builders
├── main.py                    # Interactive 3D viewer, mixed-reality runner, and --verify suite
├── benchmark.py               # Multi-seed quantitative comparison script
├── test_aruco_camera.py       # Printable ArUco generator and live camera pose/jitter check
├── assets/
│   ├── aruco_id0_8cm.png      # Printable DICT_4X4_50 ID 0 marker (8 cm @ 300 DPI)
│   └── demo_trajectories.png  # Simulated 3D trajectory preview
├── requirements.txt           # Core simulation dependencies
├── requirements-hardware.txt  # Optional DJI Tello + OpenCV ArUco dependencies
├── .gitignore
└── LICENSE
```

---

## License

MIT License — see [LICENSE](LICENSE).
