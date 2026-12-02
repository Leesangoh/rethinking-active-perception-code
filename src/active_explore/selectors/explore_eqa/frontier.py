"""Frontier clustering, semantic sampling, and free-space path planning."""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label

from .tsdf import Map2D


FOUR_CONNECTED = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


@dataclass
class Frontier:
    cell: tuple
    cells: np.ndarray
    normal: np.ndarray  # Unit XY vector pointing into unexplored space.


def reachable_free(grid: Map2D, start):
    """Connected component containing the camera; unknown space is excluded."""
    start = tuple(np.asarray(start, dtype=int))
    if not grid.contains(start) or not grid.free[start]:
        return np.zeros_like(grid.free)
    components, _ = label(grid.free, structure=FOUR_CONNECTED)
    return components == components[start]


def frontier_mask(grid: Map2D):
    unexplored = ~grid.explored & ~grid.occupied
    return grid.free & grid.explored & binary_dilation(unexplored, structure=FOUR_CONNECTED)


def find_frontiers(grid: Map2D, reachable=None, cluster_radius=0.75, min_cells=2):
    """Cluster connected frontier cells, splitting long/curved boundaries.

    Spatial subdivision prevents one large room boundary becoming a single
    frontier with cancelling normals. Representatives are actual free cells.
    """
    if cluster_radius <= 0 or min_cells < 1:
        raise ValueError("Frontier clustering parameters must be positive")
    mask = frontier_mask(grid)
    if reachable is not None:
        mask &= reachable
    components, count = label(mask, structure=np.ones((3, 3), dtype=bool))
    unexplored = ~grid.explored & ~grid.occupied
    gradients = np.stack(np.gradient(gaussian_filter(unexplored.astype(float), 1.0)), axis=-1)
    frontiers = []
    for component in range(1, count + 1):
        cells = np.argwhere(components == component)
        if len(cells) < min_cells:
            continue
        seeds = [0]
        squared = np.sum((cells - cells[0]) ** 2, axis=1)
        while squared.max() > (cluster_radius / grid.voxel_size) ** 2:
            index = int(np.argmax(squared))
            seeds.append(index)
            squared = np.minimum(squared, np.sum((cells - cells[index]) ** 2, axis=1))
        distances = np.sum((cells[:, None, :] - cells[seeds][None, :, :]) ** 2, axis=2)
        groups = np.argmin(distances, axis=1)
        for group in range(len(seeds)):
            members = cells[groups == group]
            center = members[np.argmin(np.sum((members - members.mean(axis=0)) ** 2, axis=1))]
            normal = gradients[tuple(center)].copy()
            if np.linalg.norm(normal) < 1e-8:
                # A frontier always has at least one unexplored cardinal neighbor.
                for delta in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                    neighbor = center + delta
                    if grid.contains(neighbor) and unexplored[tuple(neighbor)]:
                        normal = np.asarray(delta, dtype=float)
                        break
            normal /= np.linalg.norm(normal)
            frontiers.append(Frontier(tuple(int(x) for x in center), members, normal))
    return sorted(frontiers, key=lambda frontier: frontier.cell)


def normal_cells(frontier: Frontier, grid: Map2D, distance=3.0):
    """Sample up to 3 m beyond a frontier, without clipping onto map edges."""
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Normal extension must be positive")
    offsets = np.arange(1, int(np.floor(distance / grid.voxel_size)) + 1)
    cells = np.rint(np.asarray(frontier.cell) + offsets[:, None] * frontier.normal).astype(int)
    cells = cells[grid.contains(cells)]
    # Rounding a diagonal ray can hit a cell twice; each spatial sample counts once.
    if len(cells):
        keep = np.r_[True, np.any(np.diff(cells, axis=0), axis=1)]
        cells = cells[keep]
    return cells.reshape(-1, 2)


def frontier_distribution(frontiers, grid: Map2D, normal_distance=3.0):
    """Explore-EQA paper Eq. A6: normalized exp(SV_frontier + mean(SV_normal))."""
    scores = []
    for frontier in frontiers:
        cells = normal_cells(frontier, grid, normal_distance)
        normal_value = float(grid.semantic[cells[:, 0], cells[:, 1]].mean()) if len(cells) else 0.0
        scores.append(float(grid.semantic[frontier.cell]) + normal_value)
    scores = np.asarray(scores, dtype=float)
    if not len(scores):
        return scores, scores.copy()
    if not np.isfinite(scores).all():
        raise ValueError("Frontier semantic scores must be finite")
    weights = np.exp(scores - scores.max())
    return weights / weights.sum(), scores


def sample_frontier(frontiers, grid: Map2D, rng, normal_distance=3.0):
    probabilities, scores = frontier_distribution(frontiers, grid, normal_distance)
    if not len(frontiers):
        return None, probabilities, scores
    index = int(rng.choice(len(frontiers), p=probabilities))
    return frontiers[index], probabilities, scores


def shortest_path(grid: Map2D, start, goal):
    """8-connected A* on observed free cells, with no diagonal corner cutting."""
    start, goal = tuple(int(x) for x in start), tuple(int(x) for x in goal)
    if not grid.contains(start) or not grid.contains(goal) or not grid.free[start] or not grid.free[goal]:
        return []
    queue = [(math.dist(start, goal), 0.0, start)]
    costs, parents = {start: 0.0}, {}
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cost > costs[cell]:
            continue
        if cell == goal:
            path = [cell]
            while path[-1] != start:
                path.append(parents[path[-1]])
            return list(reversed(path))
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            neighbor = (cell[0] + dx, cell[1] + dy)
            if not grid.contains(neighbor) or not grid.free[neighbor]:
                continue
            if dx and dy and not (grid.free[cell[0] + dx, cell[1]] and grid.free[cell[0], cell[1] + dy]):
                continue
            next_cost = cost + math.hypot(dx, dy)
            if next_cost < costs.get(neighbor, float("inf")):
                costs[neighbor] = next_cost
                parents[neighbor] = cell
                heapq.heappush(queue, (next_cost + math.dist(neighbor, goal), next_cost, neighbor))
    return []
