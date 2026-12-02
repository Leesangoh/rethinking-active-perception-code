"""CPU projective TSDF fusion and a camera-height exploration map.

World coordinates are metric, Z-up. ``cam2world`` maps optical camera axes
(X right, Y down, Z forward) to world axes; depth is optical Z, not ray length.
The fusion equations follow Explore-EQA Sec. IV-B / volumetric TSDF fusion.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class MapConfig:
    voxel_size: float = 0.1
    room_size: float = 20.0
    room_height: float = 3.5
    max_range: float = 8.0
    height_band: float = 0.2  # Half-width around the current camera height.
    camera_clearance: float = 0.4
    semantic_radius: float = 1.0
    semantic_sigma: float = 0.5

    def __post_init__(self):
        values = vars(self)
        if any(not np.isfinite(value) or value <= 0 for value in values.values()):
            raise ValueError("Map dimensions, ranges, and smoothing scales must be positive")
        if self.room_height < 2 * self.height_band:
            raise ValueError("Room height must contain the camera height band")


def project_points(points, intrinsics, cam2world):
    """Return continuous image XY and optical depth for world XYZ points."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    transform = np.asarray(cam2world, dtype=float)
    camera = (points - transform[:3, 3]) @ transform[:3, :3]
    pixels_h = camera @ np.asarray(intrinsics, dtype=float).T
    pixels = np.full((len(points), 2), np.nan)
    positive = camera[:, 2] > 1e-6
    pixels[positive] = pixels_h[positive, :2] / pixels_h[positive, 2:3]
    return pixels, camera[:, 2]


@dataclass
class Map2D:
    """Arrays indexed by world (X, Y), rather than image (row, column)."""

    free: np.ndarray
    occupied: np.ndarray
    explored: np.ndarray
    semantic: np.ndarray
    origin: np.ndarray
    voxel_size: float

    def world_to_cell(self, xy):
        return np.floor((np.asarray(xy)[..., :2] - self.origin[:2]) / self.voxel_size).astype(int)

    def cell_to_world(self, cells):
        return self.origin[:2] + (np.asarray(cells) + 0.5) * self.voxel_size

    def contains(self, cells):
        cells = np.asarray(cells)
        return ((cells >= 0) & (cells < np.asarray(self.free.shape))).all(axis=-1)

    def segment_free(self, start_xy, end_xy):
        """Check the entire primitive, including cells touched at grid corners."""
        start_xy, end_xy = np.asarray(start_xy)[:2], np.asarray(end_xy)[:2]
        count = max(2, int(np.ceil(np.linalg.norm(end_xy - start_xy) / (self.voxel_size / 4))) + 1)
        cells = self.world_to_cell(np.linspace(start_xy, end_xy, count))
        if not self.contains(cells).all() or not self.free[cells[:, 0], cells[:, 1]].all():
            return False
        # A diagonal cannot squeeze between two occupied/unknown cells.
        for first, second in zip(cells[:-1], cells[1:]):
            if np.all(first != second):
                if not (self.free[first[0], second[1]] and self.free[second[0], first[1]]):
                    return False
        return True


class TSDFMap:
    """Growing indoor map. Storage is anchored on the first RGB-D capture.

    Unobserved voxels have zero weight, so their initial TSDF cannot imply free
    space. Allocation and fusion are bounded by a local 8 m sensing range; old
    observations and semantic values survive map growth.
    """

    def __init__(self, config=None, bounds=None):
        self.config = config or MapConfig()
        self.voxel_size = self.config.voxel_size
        self.truncation = 5 * self.voxel_size
        self.origin = np.zeros(3)
        self.tsdf = np.empty((0, 0, 0), dtype=np.float32)
        self.weights = np.zeros_like(self.tsdf)
        self.seen = np.zeros(self.tsdf.shape, dtype=bool)
        self.semantic_sum = np.empty((0, 0), dtype=np.float64)
        self.semantic_weight = np.zeros_like(self.semantic_sum)
        self.semantic = np.zeros_like(self.semantic_sum)
        self.camera_positions = []
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
                raise ValueError("bounds must be finite increasing XYZ intervals, shape (3, 2)")
            self._allocate(bounds[:, 0], bounds[:, 1])

    @property
    def bounds(self):
        return np.column_stack((self.origin, self.origin + np.asarray(self.tsdf.shape) * self.voxel_size))

    def _allocate(self, lower, upper):
        self.origin = np.floor(np.asarray(lower) / self.voxel_size) * self.voxel_size
        shape = np.ceil((np.asarray(upper) - self.origin) / self.voxel_size).astype(int)
        self.tsdf = np.ones(tuple(shape), dtype=np.float32)
        self.weights = np.zeros(tuple(shape), dtype=np.float32)
        self.seen = np.zeros(tuple(shape), dtype=bool)
        self.semantic_sum = np.zeros(tuple(shape[:2]), dtype=np.float64)
        self.semantic_weight = np.zeros_like(self.semantic_sum)
        self.semantic = np.zeros_like(self.semantic_sum)

    def _ensure_camera_bounds(self, position):
        cfg = self.config
        if not self.tsdf.size:
            half = cfg.room_size / 2
            below = min(1.5, cfg.room_height / 2)
            self._allocate(position - [half, half, below], position + [half, half, cfg.room_height - below])
        lower = position - [cfg.max_range + self.truncation, cfg.max_range + self.truncation, cfg.height_band]
        upper = position + [cfg.max_range + self.truncation, cfg.max_range + self.truncation, cfg.height_band]
        # Grow in 2 m blocks, keeping the existing voxel lattice and world origin.
        block = max(1, int(np.ceil(2.0 / self.voxel_size)))
        before = np.maximum(0, np.ceil((self.origin - lower) / self.voxel_size)).astype(int)
        after = np.maximum(0, np.ceil((upper - self.bounds[:, 1]) / self.voxel_size)).astype(int)
        before = ((before + block - 1) // block) * block
        after = ((after + block - 1) // block) * block
        if not (before.any() or after.any()):
            return
        padding = list(zip(before, after))
        self.tsdf = np.pad(self.tsdf, padding, constant_values=1)
        self.weights = np.pad(self.weights, padding)
        self.seen = np.pad(self.seen, padding)
        self.semantic_sum = np.pad(self.semantic_sum, padding[:2])
        self.semantic_weight = np.pad(self.semantic_weight, padding[:2])
        self.origin -= before * self.voxel_size
        self._smooth_semantics()

    def integrate(self, depth_linear, intrinsics, cam2world):
        """Fuse one metric linear-depth image; return the updated voxel count."""
        depth = np.asarray(depth_linear, dtype=float)
        intrinsics, cam2world = np.asarray(intrinsics, dtype=float), np.asarray(cam2world, dtype=float)
        if depth.ndim != 2 or not depth.size:
            raise ValueError("depth_linear must be a nonempty H x W image")
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0:
            raise ValueError("intrinsics must be a finite 3 x 3 pinhole matrix")
        if (cam2world.shape != (4, 4) or not np.isfinite(cam2world).all()
                or not np.allclose(cam2world[3], [0, 0, 0, 1])
                or not np.allclose(cam2world[:3, :3].T @ cam2world[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(cam2world[:3, :3]), 1, atol=1e-4)):
            raise ValueError("cam2world must be a rigid optical-camera-to-world transform")
        position = cam2world[:3, 3]
        self._ensure_camera_bounds(position)
        self.camera_positions.append(position.copy())
        height, width = depth.shape
        updated = 0
        # Chunked projection avoids allocating a full volume-sized XYZ tensor.
        for offset in range(0, self.tsdf.size, 65536):
            flat = np.arange(offset, min(offset + 65536, self.tsdf.size))
            cells = np.column_stack(np.unravel_index(flat, self.tsdf.shape))
            world = self.origin + (cells + 0.5) * self.voxel_size
            near = np.linalg.norm(world - position, axis=1) <= self.config.max_range
            flat, world = flat[near], world[near]
            pixels, z = project_points(world, intrinsics, cam2world)
            visible = (z > 1e-6) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width - 0.5)
            visible &= (pixels[:, 1] >= 0) & (pixels[:, 1] < height - 0.5)
            flat, z = flat[visible], z[visible]
            uv = np.rint(pixels[visible]).astype(int)
            measured = depth[uv[:, 1], uv[:, 0]]
            signed = measured - z
            valid = np.isfinite(measured) & (measured > 0) & (signed >= -self.truncation)
            flat, signed, uv = flat[valid], signed[valid], uv[valid]
            old_weight = self.weights.flat[flat]
            self.tsdf.flat[flat] = (self.tsdf.flat[flat] * old_weight + np.clip(signed / self.truncation, -1, 1)) / (old_weight + 1)
            self.weights.flat[flat] = old_weight + 1
            # Explore-EQA paper, Appendix B: central 50% horizontally, lower 50% vertically.
            narrow = (uv[:, 0] >= width * 0.25) & (uv[:, 0] < width * 0.75) & (uv[:, 1] >= height * 0.5)
            self.seen.flat[flat[narrow]] = True
            updated += len(flat)
        return updated

    def projection(self, camera_height):
        """Conservative occupancy in a band around the flying camera's height.

        Unlike a ground robot, the native camera does not need floor-to-head
        clearance. All band voxels must be observed free; any measured surface
        blocks the column. A visited camera footprint bridges its near blind spot
        but never clears a measured obstacle.
        """
        if not self.tsdf.size:
            raise ValueError("Fuse a capture before projecting the map")
        heights = self.origin[2] + (np.arange(self.tsdf.shape[2]) + 0.5) * self.voxel_size
        band = np.abs(heights - camera_height) <= max(self.config.height_band, self.voxel_size / 2)
        if not band.any():
            raise ValueError("Camera height is outside the map")
        observed = self.weights[:, :, band] > 0
        # Half a voxel of clearance also covers a surface between voxel centers.
        positive = self.tsdf[:, :, band] > (0.5 * self.voxel_size / self.truncation)
        occupied = (observed & ~positive).any(axis=2)
        free = (observed & positive).all(axis=2) & ~occupied
        explored = self.seen[:, :, band].any(axis=2) & free
        grid = Map2D(free, occupied, explored, self.semantic, self.origin.copy(), self.voxel_size)
        radius = int(np.ceil(self.config.camera_clearance / self.voxel_size))
        for position in self.camera_positions:
            if abs(position[2] - camera_height) > self.config.height_band:
                continue
            center = grid.world_to_cell(position)
            lo = np.maximum(0, center - radius)
            hi = np.minimum(free.shape, center + radius + 1)
            cells = np.stack(np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij"), axis=-1)
            disk = np.linalg.norm(grid.cell_to_world(cells) - position[:2], axis=-1) <= self.config.camera_clearance
            region = np.s_[lo[0]:hi[0], lo[1]:hi[1]]
            clear = disk & ~occupied[region]
            free[region] |= clear
            explored[region] |= clear
        return grid

    def update_semantics(self, points_xy, values):
        """Average point SVs in 1 m disks, then Gaussian-smooth the 2D map."""
        points = np.asarray(points_xy, dtype=float).reshape(-1, 2)
        values = np.asarray(values, dtype=float)
        if values.shape != (len(points),) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("One finite nonnegative semantic value is required per point")
        for point, value in zip(points, values):
            center = np.floor((point - self.origin[:2]) / self.voxel_size).astype(int)
            radius = int(np.ceil(self.config.semantic_radius / self.voxel_size))
            lo = np.maximum(0, center - radius)
            hi = np.minimum(self.semantic.shape, center + radius + 1)
            if np.any(hi <= lo):
                continue
            xx, yy = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
            world = self.origin[:2] + (np.stack((xx, yy), axis=-1) + 0.5) * self.voxel_size
            mask = np.linalg.norm(world - point, axis=-1) <= self.config.semantic_radius
            region = np.s_[lo[0]:hi[0], lo[1]:hi[1]]
            self.semantic_sum[region] += mask * value
            self.semantic_weight[region] += mask
        self._smooth_semantics()

    def _smooth_semantics(self):
        means = np.divide(self.semantic_sum, self.semantic_weight, out=np.zeros_like(self.semantic_sum), where=self.semantic_weight > 0)
        self.semantic = gaussian_filter(means, self.config.semantic_sigma / self.voxel_size, mode="constant")
