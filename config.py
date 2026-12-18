"""Central configuration parameters (SI units) for 3D multi-drone swarm control."""

import numpy as np

# Runtime defaults
MODE = "SIM"                    # "SIM" | "TELLO_MIXED_REALITY"
CONTROLLER = "CBF-QP"           # "CBF-QP" | "U-BVC"
UNCERTAINTY_MODE = "DIRECTIONAL"  # "DIRECTIONAL" | "ISOTROPIC"
SCENARIO = "obstacle_tunnel"    # "downwash_swap" | "obstacle_tunnel" | "geofence_stress" | "mixed_reality"

# Control loop timing
DT = 0.05                       # 20 Hz control loop (s)
WATCHDOG_TIMEOUT = 0.35         # Telemetry timeout before emergency land (s)

# Indoor flight volume / 6-plane geofence: (x_min, x_max, y_min, y_max, z_min, z_max)
# z_min = 0.30 m keeps vehicles above near-floor ground effect
ROOM_BOUNDS = (0.0, 3.0, 0.0, 3.0, 0.30, 2.00)

# Vehicle footprint & static obstacle clearance (m)
ROBOT_R = 0.18                  # Horizontal radius (covers DJI Tello + prop guards)
ROBOT_Z_R = 0.12                # Vertical half-height for static obstacle clearance
OBS_MARGIN = 0.08               # Additional static obstacle inflation margin

# Inter-agent downwash ellipsoid semi-axes (m), r_z ~= 2.5 * r_xy
DOWNWASH_R_XY = 0.42
DOWNWASH_R_Z = 1.05

# Velocity and yaw-rate limits
V_XY_MAX = 0.35                 # m/s (indoor-safe limit)
V_Z_MAX = 0.30                  # m/s
W_MAX = 1.00                    # rad/s

# Safety filter & tracking gains
CBF_GAMMA = 0.7                 # Class-K decay rate for obstacles and inter-agent CBFs
CBF_GAMMA_GEO = 1.6             # Class-K decay rate for 6-plane geofence
UBVC_HORIZON = 0.35             # Planning horizon tau for U-BVC (s)
SIGMA_K = 2.0                   # Uncertainty inflation factor (~95% 1D confidence)

KP_POS = 1.2                    # Proportional gain for nominal velocity controller
KP_YAW = 1.5                    # Yaw stabilization gain (holds yaw near 0 rad)
WAYPOINT_TOL = 0.16             # m
GOAL_TOL = 0.12                 # m
VOXEL_RES = 0.15                # 3D voxel grid resolution for global A* (m)

# Simulation dynamics (first-order actuation lag, UDP delay, downwash disturbance)
DRONE_TAU = 0.20                # First-order velocity time constant (s)
SIM_LATENCY_MS = 60.0           # Simulated command link latency (ms)
DOWNWASH_STRENGTH = 1.6         # Downward acceleration disturbance (m/s^2)

# Anisotropic EKF process and measurement noise (sigma_xy > sigma_z due to ToF laser)
Q_BODY_STD = np.array([0.08, 0.08, 0.025, 0.05], dtype=float)  # [vx, vy, vz, yaw] / sqrt(s)
TOF_STD = 0.015                 # Downward ToF rangefinder std (m)
ARUCO_POS_STD = np.array([0.035, 0.035, 0.04], dtype=float)    # m
ARUCO_YAW_STD = 0.06            # rad
ARUCO_UPDATE_PROB = 0.45        # Simulated camera detection probability per step

# Hardware interface (DJI Tello + overhead ArUco camera)
TELLO_MAX_SPEED_MS = 0.60       # Velocity corresponding to RC = 100
TELLO_MAX_YAW_RADS = 1.20       # Yaw rate corresponding to RC = 100
ARUCO_CAMERA_INDEX = 0
ARUCO_MARKER_ID = 0             # DICT_4X4_50 marker mounted on top of the drone
ARUCO_MARKER_SIZE_M = 0.08      # Physical black-square side length (m)
ARUCO_FX = 800.0                # Fallback focal length in px if no calibration file is loaded
ARUCO_FY = 800.0
ROOM_CENTER_XY = (1.5, 1.5)     # World (x, y) below the overhead camera optical axis (m)
CAMERA_HEIGHT_M = 2.4           # Overhead camera height above floor (m)

# Optional JSON-over-UDP telemetry stream (e.g., for external ROS 2 bridge)
UDP_ENABLED = True
UDP_IP = "127.0.0.1"
UDP_PORT = 5005
