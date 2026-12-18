"""Autonomous 3D quadrotor agent: Joseph-form anisotropic EKF, A* tracking, and safety filtering."""

import math
import time
from collections import deque
from typing import List, Optional, Tuple
import numpy as np

import config
import geometry
from drone_hal import BaseDroneHAL
from models import GoalNode3D, Obstacle3D
from planners import VoxelGrid3D, compute_astar_path_3d


class DroneAgent:
    """Single-agent estimation, planning, safety filtering, and watchdog loop."""

    def __init__(
        self,
        agent_id: int,
        init_pos: np.ndarray,
        goal: GoalNode3D,
        hal: BaseDroneHAL,
        is_real: bool = False,
        color: str = "tab:blue",
    ):
        self.id = agent_id
        self.hal = hal
        self.is_real = is_real
        self.color = color
        self.goal = goal

        # EKF state vector: [x, y, z, yaw]
        self.x_hat = np.array([init_pos[0], init_pos[1], init_pos[2], 0.0], dtype=float)
        self.P = np.diag([0.04**2, 0.04**2, 0.015**2, 0.05**2]).astype(float)

        self.path: List[np.ndarray] = [goal.as_array()]
        self.wp_idx = 0
        self.vel_cmd = np.zeros(3, dtype=float)
        self.last_feasible = True
        self.last_telemetry_time = time.perf_counter()
        self.watchdog_triggered = False

        self.trail: deque = deque(maxlen=250)
        self.trail.append(self.pos_est.copy())

    @property
    def pos_est(self) -> np.ndarray:
        return self.x_hat[:3]

    @property
    def yaw_est(self) -> float:
        return float(self.x_hat[3])

    @property
    def P_xyz(self) -> np.ndarray:
        return self.P[:3, :3]

    def plan_path(
        self,
        obstacles: List[Obstacle3D],
        room_bounds: Tuple[float, float, float, float, float, float],
        grid: Optional[VoxelGrid3D] = None,
    ) -> None:
        self.path = compute_astar_path_3d(
            self.pos_est, self.goal.as_array(), obstacles, room_bounds, grid=grid
        )
        self.wp_idx = 0

    def ekf_predict(self, v_body: np.ndarray, yaw_rate: float, dt: float) -> None:
        """Propagate 4D holonomic state and anisotropic process covariance."""
        vx_b, vy_b, vz = float(v_body[0]), float(v_body[1]), float(v_body[2])
        th = self.yaw_est
        c, s = math.cos(th), math.sin(th)

        self.x_hat[0] += (vx_b * c - vy_b * s) * dt
        self.x_hat[1] += (vx_b * s + vy_b * c) * dt
        self.x_hat[2] += vz * dt
        self.x_hat[3] = geometry.wrap_pi(th + yaw_rate * dt)

        F = np.eye(4, dtype=float)
        F[0, 3] = (-vx_b * s - vy_b * c) * dt
        F[1, 3] = (vx_b * c - vy_b * s) * dt

        R4 = np.eye(4, dtype=float)
        R4[0, 0], R4[0, 1] = c, -s
        R4[1, 0], R4[1, 1] = s, c
        Q_body = np.diag(config.Q_BODY_STD ** 2) * dt
        Q_world = R4 @ Q_body @ R4.T

        self.P = F @ self.P @ F.T + Q_world
        self.P = 0.5 * (self.P + self.P.T)

    def _joseph_update(self, z_innov: np.ndarray, H: np.ndarray, R: np.ndarray) -> None:
        """Joseph-form EKF measurement update for numerical symmetry and PSD stability."""
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x_hat = self.x_hat + K @ z_innov
        self.x_hat[3] = geometry.wrap_pi(self.x_hat[3])

        I_KH = np.eye(4, dtype=float) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def ekf_update_tof(self, z_tof: float) -> None:
        """Fuse downward ToF laser height measurement."""
        H = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=float)
        R = np.array([[config.TOF_STD ** 2]], dtype=float)
        innov = np.array([z_tof - self.x_hat[2]], dtype=float)
        self._joseph_update(innov, H, R)

    def ekf_update_aruco(self, pose_meas: np.ndarray) -> None:
        """Fuse full [x, y, z, yaw] pose estimate from the overhead ArUco camera."""
        H = np.eye(4, dtype=float)
        R = np.diag([
            config.ARUCO_POS_STD[0] ** 2,
            config.ARUCO_POS_STD[1] ** 2,
            config.ARUCO_POS_STD[2] ** 2,
            config.ARUCO_YAW_STD ** 2,
        ])
        innov = pose_meas - self.x_hat
        innov[3] = geometry.wrap_pi(innov[3])
        self._joseph_update(innov, H, R)

    def compute_nominal_velocity(self) -> np.ndarray:
        """Compute saturated proportional world-frame velocity toward the active waypoint."""
        while self.wp_idx < len(self.path) - 1:
            if float(np.linalg.norm(self.path[self.wp_idx] - self.pos_est)) < config.WAYPOINT_TOL:
                self.wp_idx += 1
            else:
                break

        target = self.path[self.wp_idx]
        err = target - self.pos_est
        if self.wp_idx == len(self.path) - 1 and float(np.linalg.norm(err)) < config.GOAL_TOL:
            return np.zeros(3, dtype=float)

        u_nom = config.KP_POS * err
        v_xy = math.hypot(u_nom[0], u_nom[1])
        if v_xy > config.V_XY_MAX:
            u_nom[0] *= config.V_XY_MAX / v_xy
            u_nom[1] *= config.V_XY_MAX / v_xy
        u_nom[2] = float(np.clip(u_nom[2], -config.V_Z_MAX, config.V_Z_MAX))
        return u_nom

    def compute_and_step(
        self,
        neighbors: List[Tuple[np.ndarray, np.ndarray]],
        obstacles: List[Obstacle3D],
        room_bounds: Tuple[float, float, float, float, float, float],
        dt: float,
        controller: str = config.CONTROLLER,
        uncertainty_mode: str = config.UNCERTAINTY_MODE,
    ) -> np.ndarray:
        """Execute one sense -> EKF -> safety filter -> body-velocity command cycle."""
        now = time.perf_counter()
        telem = self.hal.get_state()

        if telem is None:
            if (now - self.last_telemetry_time) > config.WATCHDOG_TIMEOUT:
                self.watchdog_triggered = True
                self.vel_cmd[:] = 0.0
                self.hal.emergency_land()
            else:
                self.hal.hover()
            return self.vel_cmd

        self.last_telemetry_time = now
        self.ekf_predict(telem.v_body, telem.yaw_rate, dt)
        self.ekf_update_tof(telem.z_tof)
        if telem.aruco_pose is not None:
            self.ekf_update_aruco(telem.aruco_pose)

        u_nom = self.compute_nominal_velocity()

        if controller == "U-BVC":
            u_safe, feasible = geometry.ubvc_qp_3d(
                self.pos_est, self.P_xyz, u_nom, neighbors, obstacles, room_bounds, uncertainty_mode
            )
        else:
            u_safe, feasible = geometry.cbf_qp_3d(
                self.pos_est, self.P_xyz, u_nom, neighbors, obstacles, room_bounds, uncertainty_mode
            )

        self.vel_cmd = u_safe
        self.last_feasible = feasible

        # Transform world-frame safe velocity into FLU body frame
        c, s = math.cos(self.yaw_est), math.sin(self.yaw_est)
        vx_b = u_safe[0] * c + u_safe[1] * s
        vy_b = -u_safe[0] * s + u_safe[1] * c
        vz = float(u_safe[2])
        yaw_rate_cmd = float(
            np.clip(config.KP_YAW * geometry.wrap_pi(0.0 - self.yaw_est), -config.W_MAX, config.W_MAX)
        )

        self.hal.send_velocity_body(vx_b, vy_b, vz, yaw_rate_cmd)
        self.trail.append(self.pos_est.copy())
        return u_safe
