"""3D voxel grid representation and 26-connected A* planner with line-of-sight smoothing."""

import heapq
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

import config
from models import Obstacle3D


class VoxelGrid3D:
    """Discrete 3D occupancy grid inflated by vehicle footprint and safety margins."""

    def __init__(
        self,
        obstacles: List[Obstacle3D],
        room_bounds: Tuple[float, float, float, float, float, float],
        res: float = config.VOXEL_RES,
    ):
        self.bounds = room_bounds
        self.res = res
        self.origin = np.array([room_bounds[0], room_bounds[2], room_bounds[4]], dtype=float)
        self.nx = max(2, int(math.ceil((room_bounds[1] - room_bounds[0]) / res)))
        self.ny = max(2, int(math.ceil((room_bounds[3] - room_bounds[2]) / res)))
        self.nz = max(2, int(math.ceil((room_bounds[5] - room_bounds[4]) / res)))

        r_xy = config.ROBOT_R + config.OBS_MARGIN
        r_z = config.ROBOT_Z_R + config.OBS_MARGIN
        self.occupied = np.zeros((self.nx, self.ny, self.nz), dtype=bool)

        for ix in range(self.nx):
            for iy in range(self.ny):
                for iz in range(self.nz):
                    p = self.idx_to_world((ix, iy, iz))
                    if (
                        p[0] < room_bounds[0] + config.ROBOT_R
                        or p[0] > room_bounds[1] - config.ROBOT_R
                        or p[1] < room_bounds[2] + config.ROBOT_R
                        or p[1] > room_bounds[3] - config.ROBOT_R
                        or p[2] < room_bounds[4]
                        or p[2] > room_bounds[5] - config.ROBOT_Z_R
                    ):
                        self.occupied[ix, iy, iz] = True
                        continue
                    for obs in obstacles:
                        if obs.contains_inflated(p, r_xy, r_z):
                            self.occupied[ix, iy, iz] = True
                            break

    def world_to_idx(self, p: np.ndarray) -> Tuple[int, int, int]:
        idx = np.floor((p - self.origin) / self.res).astype(int)
        ix = int(np.clip(idx[0], 0, self.nx - 1))
        iy = int(np.clip(idx[1], 0, self.ny - 1))
        iz = int(np.clip(idx[2], 0, self.nz - 1))
        return (ix, iy, iz)

    def idx_to_world(self, idx: Tuple[int, int, int]) -> np.ndarray:
        return self.origin + (np.array(idx, dtype=float) + 0.5) * self.res

    def nearest_free(self, idx: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """Project an occupied voxel index onto the closest free voxel within radius 4."""
        if not self.occupied[idx]:
            return idx
        best = idx
        best_d2 = 1e9
        for r in range(1, 5):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        nx_i = int(np.clip(idx[0] + dx, 0, self.nx - 1))
                        ny_i = int(np.clip(idx[1] + dy, 0, self.ny - 1))
                        nz_i = int(np.clip(idx[2] + dz, 0, self.nz - 1))
                        if not self.occupied[nx_i, ny_i, nz_i]:
                            d2 = dx * dx + dy * dy + dz * dz
                            if d2 < best_d2:
                                best_d2 = d2
                                best = (nx_i, ny_i, nz_i)
            if best_d2 < 1e9:
                return best
        return idx

    def line_free(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        """Check collision-free line of sight between p1 and p2 by dense sampling."""
        dist = float(np.linalg.norm(p2 - p1))
        steps = max(2, int(math.ceil(dist / (0.5 * self.res))))
        for s in range(steps + 1):
            p = p1 + (s / steps) * (p2 - p1)
            if self.occupied[self.world_to_idx(p)]:
                return False
        return True


def compute_astar_path_3d(
    start: np.ndarray,
    goal: np.ndarray,
    obstacles: List[Obstacle3D],
    room_bounds: Tuple[float, float, float, float, float, float],
    grid: Optional[VoxelGrid3D] = None,
) -> List[np.ndarray]:
    """Compute a 26-connected 3D A* path and simplify it via greedy line-of-sight pruning."""
    if grid is None:
        grid = VoxelGrid3D(obstacles, room_bounds)

    goal_clipped = np.array([
        np.clip(goal[0], room_bounds[0] + config.ROBOT_R, room_bounds[1] - config.ROBOT_R),
        np.clip(goal[1], room_bounds[2] + config.ROBOT_R, room_bounds[3] - config.ROBOT_R),
        np.clip(goal[2], room_bounds[4] + 0.02, room_bounds[5] - config.ROBOT_Z_R),
    ], dtype=float)

    s_idx = grid.nearest_free(grid.world_to_idx(start))
    g_idx = grid.nearest_free(grid.world_to_idx(goal_clipped))

    if s_idx == g_idx:
        return [goal.copy()]

    moves = [
        (dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz))
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    open_heap: List[Tuple[float, Tuple[int, int, int]]] = [(0.0, s_idx)]
    came_from: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
    g_score: Dict[Tuple[int, int, int], float] = {s_idx: 0.0}
    closed = set()

    found = False
    while open_heap:
        _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        if curr == g_idx:
            found = True
            break
        closed.add(curr)

        cx, cy, cz = curr
        curr_g = g_score[curr]
        for dx, dy, dz, cost in moves:
            nx_i, ny_i, nz_i = cx + dx, cy + dy, cz + dz
            if not (0 <= nx_i < grid.nx and 0 <= ny_i < grid.ny and 0 <= nz_i < grid.nz):
                continue
            nxt = (nx_i, ny_i, nz_i)
            if nxt in closed or grid.occupied[nxt]:
                continue
            tentative = curr_g + cost
            if tentative < g_score.get(nxt, 1e18):
                came_from[nxt] = curr
                g_score[nxt] = tentative
                h = math.sqrt((nx_i - g_idx[0]) ** 2 + (ny_i - g_idx[1]) ** 2 + (nz_i - g_idx[2]) ** 2)
                heapq.heappush(open_heap, (tentative + h, nxt))

    if not found:
        return [goal.copy()]

    raw_pts: List[np.ndarray] = []
    node = g_idx
    while node != s_idx:
        raw_pts.append(grid.idx_to_world(node))
        node = came_from[node]
    raw_pts.reverse()
    raw_pts.append(goal.copy())

    smooth = [raw_pts[0]]
    i = 0
    while i < len(raw_pts) - 1:
        j = len(raw_pts) - 1
        while j > i + 1 and not grid.line_free(raw_pts[i], raw_pts[j]):
            j -= 1
        smooth.append(raw_pts[j])
        i = j
    return smooth
