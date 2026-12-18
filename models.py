"""Core data structures for 3D obstacles, goals, and HAL telemetry packets."""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Obstacle3D:
    """Axis-aligned 3D bounding box obstacle."""

    x_min: float
    y_min: float
    z_min: float
    x_max: float
    y_max: float
    z_max: float
    name: str = "box"

    @property
    def low(self) -> np.ndarray:
        return np.array([self.x_min, self.y_min, self.z_min], dtype=float)

    @property
    def high(self) -> np.ndarray:
        return np.array([self.x_max, self.y_max, self.z_max], dtype=float)

    def closest_point(self, p: np.ndarray) -> np.ndarray:
        """Return the Euclidean projection of point p onto the box."""
        return np.clip(p, self.low, self.high)

    def exit_normal(self, p: np.ndarray) -> np.ndarray:
        """Return the shortest outward face normal if p lies inside the box."""
        dists = [
            (abs(p[0] - self.x_min), np.array([-1.0, 0.0, 0.0])),
            (abs(self.x_max - p[0]), np.array([1.0, 0.0, 0.0])),
            (abs(p[1] - self.y_min), np.array([0.0, -1.0, 0.0])),
            (abs(self.y_max - p[1]), np.array([0.0, 1.0, 0.0])),
            (abs(p[2] - self.z_min), np.array([0.0, 0.0, -1.0])),
            (abs(self.z_max - p[2]), np.array([0.0, 0.0, 1.0])),
        ]
        return min(dists, key=lambda item: item[0])[1]

    def contains_inflated(self, p: np.ndarray, r_xy: float, r_z: float) -> bool:
        """Check whether p lies inside the box inflated by (r_xy, r_xy, r_z)."""
        return (
            (self.x_min - r_xy) <= p[0] <= (self.x_max + r_xy)
            and (self.y_min - r_xy) <= p[1] <= (self.y_max + r_xy)
            and (self.z_min - r_z) <= p[2] <= (self.z_max + r_z)
        )


@dataclass
class GoalNode3D:
    x: float
    y: float
    z: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)


@dataclass
class TelemetryState:
    """Sensor packet returned by a HAL implementation to the state estimator."""

    v_body: np.ndarray                       # [vx_b, vy_b, vz] in FLU body frame (m/s)
    yaw_rate: float                          # rad/s
    z_tof: float                             # Downward ToF height measurement (m)
    timestamp: float                         # Monotonic perf_counter timestamp (s)
    aruco_pose: Optional[np.ndarray] = None  # [x, y, z, yaw] in world frame, if visible
    battery: int = 100
