"""3D safety filters: ellipsoidal downwash CBF-QP, U-BVC, and 6-plane geofence."""

import math
import warnings
from typing import List, Tuple
import numpy as np
from scipy.optimize import minimize

import config
from models import Obstacle3D

try:
    import osqp
    import scipy.sparse as sp
    HAS_OSQP = True
except ImportError:
    HAS_OSQP = False


def wrap_pi(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def ellipsoid_radius_along(unit_vec: np.ndarray, r_xy: float, r_z: float) -> float:
    """Directional radius of an axisymmetric ellipsoid (r_xy, r_xy, r_z) along unit_vec."""
    nx, ny, nz = float(unit_vec[0]), float(unit_vec[1]), float(unit_vec[2])
    denom = math.sqrt((nx * nx + ny * ny) / (r_xy * r_xy) + (nz * nz) / (r_z * r_z))
    return 1.0 / max(denom, 1e-9)


def compute_sigma(P_xyz: np.ndarray, unit_vec: np.ndarray, mode: str) -> float:
    """Compute scalar position uncertainty along unit_vec from 3x3 covariance P_xyz.

    - DIRECTIONAL: sqrt(n^T P n), preserving anisotropic (xy vs z) covariance
    - ISOTROPIC:   sqrt(tr(P)), conservative spherical upper bound
    """
    if mode == "ISOTROPIC":
        return math.sqrt(max(float(np.trace(P_xyz)), 0.0))
    val = float(unit_vec @ P_xyz @ unit_vec)
    return math.sqrt(max(val, 0.0))


def solve_3d_qp(
    u_nom: np.ndarray,
    A_list: List[np.ndarray],
    b_list: List[float],
    u_min: np.ndarray,
    u_max: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Solve min 0.5 ||u - u_nom||^2 s.t. A u >= b and u_min <= u <= u_max.

    Uses OSQP when available and falls back to SciPy SLSQP otherwise.
    Returns zero velocity (safe hover) if the QP is infeasible.
    """
    u_nom = np.asarray(u_nom, dtype=float)
    if not A_list:
        return np.clip(u_nom, u_min, u_max), True

    A_lin = np.vstack(A_list).astype(float)
    b_lin = np.asarray(b_list, dtype=float)

    if HAS_OSQP:
        P_sp = sp.csc_matrix(np.eye(3, dtype=float))
        q_vec = -u_nom
        C_sp = sp.csc_matrix(np.vstack([A_lin, np.eye(3, dtype=float)]))
        l_vec = np.concatenate([b_lin, u_min])
        u_vec = np.concatenate([np.full(len(b_lin), np.inf), u_max])

        prob = osqp.OSQP()
        prob.setup(
            P=P_sp,
            q=q_vec,
            A=C_sp,
            l=l_vec,
            u=u_vec,
            verbose=False,
            polish=True,
            eps_abs=1e-4,
            eps_rel=1e-4,
            max_iter=1000,
        )
        res = prob.solve()
        if res.info.status_val in (1, 2) and res.x is not None:
            u_sol = np.clip(np.asarray(res.x, dtype=float), u_min, u_max)
            if np.all(A_lin @ u_sol >= b_lin - 1e-2):
                return u_sol, True
        return np.zeros(3, dtype=float), False

    def obj(u: np.ndarray) -> float:
        d = u - u_nom
        return 0.5 * float(d @ d)

    def grad(u: np.ndarray) -> np.ndarray:
        return u - u_nom

    constraints = [{
        "type": "ineq",
        "fun": lambda u: A_lin @ u - b_lin,
        "jac": lambda u: A_lin,
    }]
    bounds = [(float(u_min[i]), float(u_max[i])) for i in range(3)]
    x0 = np.clip(u_nom, u_min, u_max)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bounds, constraints=constraints)
    if res.success and np.all(A_lin @ res.x >= b_lin - 1e-2):
        return np.clip(res.x, u_min, u_max), True

    return np.zeros(3, dtype=float), False


def _append_geofence_constraints(
    pos: np.ndarray,
    P_xyz: np.ndarray,
    room_bounds: Tuple[float, float, float, float, float, float],
    uncertainty_mode: str,
    A_list: List[np.ndarray],
    b_list: List[float],
) -> None:
    """Append 6 linear half-space CBF constraints for the indoor flight volume."""
    x_min, x_max, y_min, y_max, z_min, z_max = room_bounds
    r_xy = config.ROBOT_R
    r_z = config.ROBOT_Z_R
    gamma = config.CBF_GAMMA_GEO
    k = config.SIGMA_K

    planes = [
        (np.array([1.0, 0.0, 0.0]),  pos[0] - (x_min + r_xy)),
        (np.array([-1.0, 0.0, 0.0]), (x_max - r_xy) - pos[0]),
        (np.array([0.0, 1.0, 0.0]),  pos[1] - (y_min + r_xy)),
        (np.array([0.0, -1.0, 0.0]), (y_max - r_xy) - pos[1]),
        (np.array([0.0, 0.0, 1.0]),  pos[2] - z_min),
        (np.array([0.0, 0.0, -1.0]), (z_max - r_z) - pos[2]),
    ]
    for normal, signed_dist in planes:
        sigma = compute_sigma(P_xyz, normal, uncertainty_mode)
        h_val = signed_dist - k * sigma
        A_list.append(normal)
        b_list.append(-gamma * h_val)


def _append_obstacle_constraints(
    pos: np.ndarray,
    P_xyz: np.ndarray,
    obstacles: List[Obstacle3D],
    uncertainty_mode: str,
    A_list: List[np.ndarray],
    b_list: List[float],
) -> None:
    """Append ellipsoidal CBF constraints for nearby static 3D obstacles."""
    r_xy_base = config.ROBOT_R + config.OBS_MARGIN
    r_z_base = config.ROBOT_Z_R + config.OBS_MARGIN

    for obs in obstacles:
        p_c = obs.closest_point(pos)
        dp = pos - p_c
        dist = float(np.linalg.norm(dp))
        if dist > 1.8:
            continue

        if dist < 1e-6:
            n = obs.exit_normal(pos)
            dp = n * 1e-3
        else:
            n = dp / dist

        sigma = compute_sigma(P_xyz, n, uncertainty_mode)
        r_xy = r_xy_base + config.SIGMA_K * sigma
        r_z = r_z_base + config.SIGMA_K * sigma

        E = np.diag([1.0 / (r_xy * r_xy), 1.0 / (r_xy * r_xy), 1.0 / (r_z * r_z)])
        h_val = float(dp @ E @ dp) - 1.0
        a_vec = 2.0 * (E @ dp)
        A_list.append(a_vec)
        b_list.append(-config.CBF_GAMMA * h_val)


def cbf_qp_3d(
    pos: np.ndarray,
    P_xyz: np.ndarray,
    u_nom: np.ndarray,
    neighbors: List[Tuple[np.ndarray, np.ndarray]],
    obstacles: List[Obstacle3D],
    room_bounds: Tuple[float, float, float, float, float, float],
    uncertainty_mode: str = "DIRECTIONAL",
) -> Tuple[np.ndarray, bool]:
    """3D ellipsoidal CBF-QP with reciprocal downwash avoidance and geofencing.

    Args:
        pos: Estimated vehicle position [x, y, z].
        P_xyz: 3x3 position covariance submatrix from the EKF.
        u_nom: Nominal world-frame velocity [vx, vy, vz].
        neighbors: List of (pos_j, P_xyz_j) tuples for neighboring agents.
        obstacles: Static 3D bounding-box obstacles.
        room_bounds: Flight volume limits (x_min, x_max, y_min, y_max, z_min, z_max).
        uncertainty_mode: "DIRECTIONAL" or "ISOTROPIC".
    """
    A_list: List[np.ndarray] = []
    b_list: List[float] = []

    _append_geofence_constraints(pos, P_xyz, room_bounds, uncertainty_mode, A_list, b_list)
    _append_obstacle_constraints(pos, P_xyz, obstacles, uncertainty_mode, A_list, b_list)

    u_nom_adj = np.asarray(u_nom, dtype=float).copy()
    tau_eff = config.DRONE_TAU + (config.SIM_LATENCY_MS / 1000.0)
    brake_xy = config.V_XY_MAX * tau_eff
    brake_z = config.V_Z_MAX * tau_eff

    for p_j, P_j in neighbors:
        dp = pos - p_j
        dist = float(np.linalg.norm(dp))
        if dist > 2.5:
            continue
        n = dp / max(dist, 1e-6)
        sigma_comb = compute_sigma(P_xyz + P_j, n, uncertainty_mode)

        # Inflate downwash ellipsoid by worst-case braking distance and combined EKF uncertainty
        r_xy = config.DOWNWASH_R_XY + brake_xy + config.SIGMA_K * sigma_comb
        r_z = config.DOWNWASH_R_Z + brake_z + config.SIGMA_K * sigma_comb

        E = np.diag([1.0 / (r_xy * r_xy), 1.0 / (r_xy * r_xy), 1.0 / (r_z * r_z)])
        h_ij = float(dp @ E @ dp) - 1.0
        a_ij = 2.0 * (E @ dp)

        # Equal 50/50 responsibility split: a_ij^T u_i >= -(gamma / 2) * h_ij
        A_list.append(a_ij)
        b_list.append(-0.5 * config.CBF_GAMMA * h_ij)

        # Right-hand tangential perturbation to break head-on symmetric deadlocks
        if h_ij < 1.2:
            d_xy = p_j[:2] - pos[:2]
            norm_xy = float(np.linalg.norm(d_xy))
            if norm_xy > 1e-4:
                dir_xy = d_xy / norm_xy
                if float(u_nom[:2] @ dir_xy) > 0.02:
                    right_xy = np.array([dir_xy[1], -dir_xy[0]], dtype=float)
                    push = 0.20 * max(0.0, 1.0 - max(0.0, h_ij) / 1.2)
                    u_nom_adj[:2] += push * right_xy

    u_max = np.array([config.V_XY_MAX, config.V_XY_MAX, config.V_Z_MAX], dtype=float)
    return solve_3d_qp(u_nom_adj, A_list, b_list, -u_max, u_max)


def ubvc_qp_3d(
    pos: np.ndarray,
    P_xyz: np.ndarray,
    u_nom: np.ndarray,
    neighbors: List[Tuple[np.ndarray, np.ndarray]],
    obstacles: List[Obstacle3D],
    room_bounds: Tuple[float, float, float, float, float, float],
    uncertainty_mode: str = "DIRECTIONAL",
) -> Tuple[np.ndarray, bool]:
    """3D Uncertainty-Buffered Voronoi Cells (U-BVC) baseline with ellipsoidal downwash buffer."""
    A_list: List[np.ndarray] = []
    b_list: List[float] = []

    _append_geofence_constraints(pos, P_xyz, room_bounds, uncertainty_mode, A_list, b_list)
    _append_obstacle_constraints(pos, P_xyz, obstacles, uncertainty_mode, A_list, b_list)

    tau = config.UBVC_HORIZON
    for p_j, _P_j in neighbors:
        dp = pos - p_j
        dist = float(np.linalg.norm(dp))
        if dist > 2.5:
            continue
        n = dp / max(dist, 1e-6)
        m_ij = 0.5 * (pos + p_j)

        r_ell = ellipsoid_radius_along(n, config.DOWNWASH_R_XY, config.DOWNWASH_R_Z)
        sigma_i = compute_sigma(P_xyz, n, uncertainty_mode)

        # Buffered Voronoi half-space over horizon tau:
        # n^T (p_i + u_i * tau - m_ij) >= 0.5 * r_ell + k * sigma_i
        margin = 0.5 * r_ell + config.SIGMA_K * sigma_i
        rhs = (margin - float(n @ (pos - m_ij))) / tau
        A_list.append(n)
        b_list.append(rhs)

    u_max = np.array([config.V_XY_MAX, config.V_XY_MAX, config.V_Z_MAX], dtype=float)
    return solve_3d_qp(u_nom, A_list, b_list, -u_max, u_max)
