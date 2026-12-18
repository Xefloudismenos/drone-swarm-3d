"""Hardware Abstraction Layer (HAL) for simulated quadrotors and real DJI Tello + ArUco."""

import math
import threading
import time
from collections import deque
from typing import List, Optional, Tuple
import numpy as np

import config
from geometry import wrap_pi
from models import TelemetryState


class BaseDroneHAL:
    """Common interface shared between physics simulation and real hardware."""

    def connect_and_takeoff(self, z_ref: float = 0.7) -> None:
        raise NotImplementedError

    def get_state(self) -> Optional[TelemetryState]:
        raise NotImplementedError

    def send_velocity_body(self, vx_b: float, vy_b: float, vz: float, yaw_rate: float) -> None:
        raise NotImplementedError

    def hover(self) -> None:
        self.send_velocity_body(0.0, 0.0, 0.0, 0.0)

    def emergency_land(self) -> None:
        self.hover()


class SimDroneHAL(BaseDroneHAL):
    """3D quadrotor plant with first-order actuation lag, command delay, downwash, and sensor noise."""

    def __init__(
        self,
        init_pos: np.ndarray,
        init_yaw: float = 0.0,
        latency_ms: float = config.SIM_LATENCY_MS,
        rng_seed: Optional[int] = None,
    ):
        self.pos_true = np.asarray(init_pos, dtype=float).copy()
        self.vel_world_true = np.zeros(3, dtype=float)
        self.yaw_true = float(init_yaw)
        self.yaw_rate_true = 0.0

        self.latency_s = latency_ms / 1000.0
        self.sim_time = 0.0
        self.cmd_queue: deque = deque()
        self.active_v_body_cmd = np.zeros(3, dtype=float)
        self.active_yaw_rate_cmd = 0.0

        self.rng = np.random.default_rng(rng_seed)
        self.landed = False
        self.telemetry_dropout = False  # Hook for watchdog fault injection
        self.downwash_events = 0

    def connect_and_takeoff(self, z_ref: float = 0.7) -> None:
        self.landed = False
        if self.pos_true[2] < 0.25:
            self.pos_true[2] = z_ref

    def send_velocity_body(self, vx_b: float, vy_b: float, vz: float, yaw_rate: float) -> None:
        if self.landed:
            return
        cmd = np.array([vx_b, vy_b, vz], dtype=float)
        self.cmd_queue.append((self.sim_time + self.latency_s, cmd, float(yaw_rate)))

    def step_physics(self, dt: float, other_true_positions: List[np.ndarray]) -> None:
        """Advance true 3D vehicle state with delayed commands, first-order drag, and downwash."""
        self.sim_time += dt
        if self.landed:
            self.vel_world_true[:] = 0.0
            self.pos_true[2] = max(0.05, self.pos_true[2] - 0.5 * dt)
            return

        while self.cmd_queue and self.cmd_queue[0][0] <= self.sim_time + 1e-9:
            _, self.active_v_body_cmd, self.active_yaw_rate_cmd = self.cmd_queue.popleft()

        c, s = math.cos(self.yaw_true), math.sin(self.yaw_true)
        vx_b, vy_b, vz_b = self.active_v_body_cmd
        v_world_target = np.array([vx_b * c - vy_b * s, vx_b * s + vy_b * c, vz_b], dtype=float)

        alpha = min(1.0, dt / max(config.DRONE_TAU, 1e-3))
        self.vel_world_true += alpha * (v_world_target - self.vel_world_true)
        self.yaw_rate_true += alpha * (self.active_yaw_rate_cmd - self.yaw_rate_true)

        # Vertical downwash disturbance when passing directly underneath another vehicle
        for p_other in other_true_positions:
            dxy = math.hypot(self.pos_true[0] - p_other[0], self.pos_true[1] - p_other[1])
            dz = p_other[2] - self.pos_true[2]
            if dxy < 0.25 and 0.05 < dz < 0.85:
                self.vel_world_true[2] -= config.DOWNWASH_STRENGTH * dt
                self.downwash_events += 1

        self.pos_true += self.vel_world_true * dt
        self.yaw_true = wrap_pi(self.yaw_true + self.yaw_rate_true * dt)
        self.pos_true[2] = max(0.05, self.pos_true[2])

    def get_state(self) -> Optional[TelemetryState]:
        if self.telemetry_dropout:
            return None

        c, s = math.cos(self.yaw_true), math.sin(self.yaw_true)
        vx_w, vy_w, vz_w = self.vel_world_true
        v_body_true = np.array([vx_w * c + vy_w * s, -vx_w * s + vy_w * c, vz_w], dtype=float)

        v_body_meas = v_body_true + self.rng.normal(0.0, [0.025, 0.025, 0.01])
        yaw_rate_meas = self.yaw_rate_true + float(self.rng.normal(0.0, 0.015))
        z_tof_meas = max(0.05, self.pos_true[2] + float(self.rng.normal(0.0, config.TOF_STD)))

        aruco_pose = None
        if self.rng.random() < config.ARUCO_UPDATE_PROB:
            aruco_pose = np.array([
                self.pos_true[0] + self.rng.normal(0.0, config.ARUCO_POS_STD[0]),
                self.pos_true[1] + self.rng.normal(0.0, config.ARUCO_POS_STD[1]),
                self.pos_true[2] + self.rng.normal(0.0, config.ARUCO_POS_STD[2]),
                wrap_pi(self.yaw_true + self.rng.normal(0.0, config.ARUCO_YAW_STD)),
            ], dtype=float)

        return TelemetryState(
            v_body=v_body_meas,
            yaw_rate=yaw_rate_meas,
            z_tof=z_tof_meas,
            timestamp=time.perf_counter(),
            aruco_pose=aruco_pose,
            battery=100,
        )

    def emergency_land(self) -> None:
        self.hover()
        self.cmd_queue.clear()
        self.active_v_body_cmd[:] = 0.0
        self.active_yaw_rate_cmd = 0.0
        self.landed = True


class TelloArucoHAL(BaseDroneHAL):
    """Hardware backend for DJI / Ryze Tello paired with an overhead ArUco tracker.

    RC axis mapping relative to a right-handed FLU body frame:
      - forward_backward: +vx_b (forward)
      - left_right:       -vy_b (+RC moves right)
      - up_down:          +vz   (upward)
      - yaw:              -yaw_rate (+RC rotates clockwise)
    """

    def __init__(
        self,
        cam_index: int = config.ARUCO_CAMERA_INDEX,
        marker_id: int = config.ARUCO_MARKER_ID,
        marker_size_m: float = config.ARUCO_MARKER_SIZE_M,
        room_center_xy: Tuple[float, float] = config.ROOM_CENTER_XY,
        camera_height_m: float = config.CAMERA_HEIGHT_M,
        calib_path: Optional[str] = None,
    ):
        from djitellopy import Tello  # Lazy import so simulation runs without hardware SDK

        self.tello = Tello()
        self.cam_index = cam_index
        self.marker_id = marker_id
        self.marker_size_m = marker_size_m
        self.room_center_xy = room_center_xy
        self.camera_height_m = camera_height_m
        self.calib_path = calib_path

        self._lock = threading.Lock()
        self._latest_aruco: Optional[np.ndarray] = None
        self._running = False
        self._cam_thread: Optional[threading.Thread] = None
        self._connected = False
        self._flying = False

    def _load_intrinsics(self, w_img: int, h_img: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.calib_path:
            data = np.load(self.calib_path)
            return data["camera_matrix"].astype(np.float64), data["dist_coeffs"].astype(np.float64)
        K = np.array(
            [[config.ARUCO_FX, 0.0, w_img / 2.0], [0.0, config.ARUCO_FY, h_img / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist = np.zeros((4, 1), dtype=np.float64)
        return K, dist

    def _aruco_loop(self) -> None:
        import cv2

        cap = cv2.VideoCapture(self.cam_index)
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

        half = self.marker_size_m / 2.0
        obj_pts = np.array([
            [-half,  half, 0.0],
            [ half,  half, 0.0],
            [ half, -half, 0.0],
            [-half, -half, 0.0],
        ], dtype=np.float32)

        K: Optional[np.ndarray] = None
        dist_coeffs: Optional[np.ndarray] = None

        while self._running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            if K is None:
                h_img, w_img = frame.shape[:2]
                K, dist_coeffs = self._load_intrinsics(w_img, h_img)

            corners, ids, _ = detector.detectMarkers(frame)
            pose_est = None
            if ids is not None:
                for corner, mid in zip(corners, ids.flatten()):
                    if int(mid) == self.marker_id:
                        ok_pnp, rvec, tvec = cv2.solvePnP(
                            obj_pts,
                            corner.reshape(4, 2).astype(np.float32),
                            K,
                            dist_coeffs,
                            flags=cv2.SOLVEPNP_IPPE_SQUARE,
                        )
                        if ok_pnp:
                            R, _ = cv2.Rodrigues(rvec)
                            yaw = math.atan2(R[1, 0], R[0, 0])
                            x_room = self.room_center_xy[0] + float(tvec[0, 0])
                            y_room = self.room_center_xy[1] - float(tvec[1, 0])
                            z_room = max(0.1, self.camera_height_m - float(tvec[2, 0]))
                            pose_est = np.array([x_room, y_room, z_room, wrap_pi(yaw)], dtype=float)
                        break

            with self._lock:
                self._latest_aruco = pose_est
        cap.release()

    def connect_and_takeoff(self, z_ref: float = 0.7) -> None:
        self.tello.connect()
        self._connected = True
        batt = self.tello.get_battery()
        print(f"[TELLO] Connected (battery: {batt}%)")
        if batt < 20:
            raise RuntimeError(f"Battery too low for flight ({batt}% < 20%).")

        self._running = True
        self._cam_thread = threading.Thread(target=self._aruco_loop, daemon=True)
        self._cam_thread.start()

        self.tello.takeoff()
        self._flying = True
        time.sleep(1.0)

    def get_state(self) -> Optional[TelemetryState]:
        if not self._connected:
            return None
        try:
            # Tello SDK reports body velocities in dm/s and downward ToF range in cm
            vx_b = float(self.tello.get_speed_x()) * 0.1
            vy_b = -float(self.tello.get_speed_y()) * 0.1
            vz = -float(self.tello.get_speed_z()) * 0.1
            z_tof = max(0.1, float(self.tello.get_distance_tof()) / 100.0)
            batt = int(self.tello.get_battery())
        except Exception:
            return None

        with self._lock:
            aruco = None if self._latest_aruco is None else self._latest_aruco.copy()
            self._latest_aruco = None

        return TelemetryState(
            v_body=np.array([vx_b, vy_b, vz], dtype=float),
            yaw_rate=0.0,
            z_tof=z_tof,
            timestamp=time.perf_counter(),
            aruco_pose=aruco,
            battery=batt,
        )

    def send_velocity_body(self, vx_b: float, vy_b: float, vz: float, yaw_rate: float) -> None:
        if not self._flying:
            return
        fb = int(np.clip(vx_b / config.TELLO_MAX_SPEED_MS * 100.0, -100, 100))
        lr = int(np.clip(-vy_b / config.TELLO_MAX_SPEED_MS * 100.0, -100, 100))
        ud = int(np.clip(vz / config.TELLO_MAX_SPEED_MS * 100.0, -100, 100))
        yw = int(np.clip(-yaw_rate / config.TELLO_MAX_YAW_RADS * 100.0, -100, 100))
        self.tello.send_rc_control(lr, fb, ud, yw)

    def emergency_land(self) -> None:
        self._running = False
        if self._connected:
            try:
                self.tello.send_rc_control(0, 0, 0, 0)
                if self._flying:
                    self.tello.land()
                    self._flying = False
            except Exception as exc:
                print(f"[TELLO] Error during emergency_land: {exc}")
            finally:
                try:
                    self.tello.end()
                except Exception:
                    pass
                self._connected = False
