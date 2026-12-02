"""Explore-EQA's exploration component, compiled to one native camera action."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..base import Decision, RoundContext, Selector as BaseSelector
from .frontier import find_frontiers, frontier_distribution, reachable_free, sample_frontier, shortest_path
from .prompts import TAU_GSV, TAU_LSV, score_view
from .tsdf import MapConfig, TSDFMap


CAMERA_ACTIONS = (
    "move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
    "turn_left", "turn_right", "turn_up", "turn_down",
)
PLANAR_ACTIONS = CAMERA_ACTIONS[:4]


def _pitch(quat):
    # OmniGibson's camera looks along local -Z, with local +Y up.
    forward = Rotation.from_quat(quat).apply([0, 0, -1])
    return float(np.arctan2(forward[2], np.linalg.norm(forward[:2])))


def _heading(quat):
    # Native translation uses world-up cross camera-right, even when pitched.
    right = Rotation.from_quat(quat).apply([1, 0, 0])
    return float(np.arctan2(right[0], -right[1]))


def _angle_error(first, second):
    return float(abs(np.arctan2(np.sin(first - second), np.cos(first - second))))


@dataclass
class Primitive:
    action: str | None
    reason: str
    reached: bool = False
    waypoint: list | None = None


def compile_primitive(sim, pos, quat, actions, path_xy, normal, grid):
    """Return one action, using only SimHandle's pure pose computation for each primitive (no rendering).

    Level pitch, turn toward the next visible waypoint, then take one native
    translation. At the frontier, face its unexplored normal. No teleportation,
    simulator execution, preview, or physical task command occurs here.
    """
    pos, quat = np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)
    allowed = [action for action in CAMERA_ACTIONS if action in actions]
    if not allowed:
        raise ValueError("Explore-EQA requires at least one native camera primitive")
    poses = {action: sim.primitive_pose(pos.copy(), quat.copy(), action) for action in allowed}
    pitch = abs(_pitch(quat))
    pitch_options = [(abs(_pitch(poses[action][1])), action) for action in ("turn_up", "turn_down") if action in poses]
    if pitch_options:
        next_pitch, action = min(pitch_options)
        if next_pitch < pitch - 1e-6:
            return Primitive(action, "level_pitch")
    path_xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    if not len(path_xy):
        return Primitive(None, "no_free_path")
    step_sizes = [np.linalg.norm(np.asarray(poses[action][0])[:2] - pos[:2]) for action in PLANAR_ACTIONS if action in poses]
    step = max(step_sizes, default=grid.voxel_size)
    tolerance = max(grid.voxel_size, step / np.sqrt(2) + 1e-6)
    at_goal = np.linalg.norm(path_xy[-1] - pos[:2]) <= tolerance
    waypoint = path_xy[-1]
    if at_goal:
        direction = np.asarray(normal)
    else:
        # Short lookahead follows corners while avoiding tiny voxel-sized moves.
        waypoint = path_xy[0]
        for candidate in path_xy[1:]:
            if np.linalg.norm(candidate - pos[:2]) > max(0.75, step):
                break
            if not grid.segment_free(pos[:2], candidate):
                break
            waypoint = candidate
        direction = waypoint - pos[:2]
        if np.linalg.norm(direction) < 1e-6:
            return Primitive(None, "no_visible_waypoint", waypoint=waypoint.tolist())
    heading = _heading(quat)
    desired = float(np.arctan2(direction[1], direction[0]))
    error = _angle_error(desired, heading)
    turns = [(_angle_error(desired, _heading(poses[action][1])), action)
             for action in ("turn_left", "turn_right") if action in poses]
    angular_step = max((_angle_error(_heading(poses[action][1]), heading) for _, action in turns), default=0.0)
    if turns and error > angular_step / 2 + 1e-6:
        _, action = min(turns)
        return Primitive(action, "face_frontier" if at_goal else "face_waypoint", waypoint=waypoint.tolist())
    if at_goal:
        if not turns and error > 1e-6:
            return Primitive(None, "frontier_orientation_unavailable", waypoint=waypoint.tolist())
        return Primitive(None, "frontier_reached", reached=True, waypoint=waypoint.tolist())
    candidates = []
    distance = np.linalg.norm(waypoint - pos[:2])
    for order, action in enumerate(PLANAR_ACTIONS):
        if action not in poses:
            continue
        next_pos = np.asarray(poses[action][0])
        next_distance = np.linalg.norm(waypoint - next_pos[:2])
        if next_distance < distance - 1e-6 and grid.segment_free(pos[:2], next_pos[:2]):
            candidates.append((next_distance, order, action))
    if candidates:
        return Primitive(min(candidates)[2], "follow_path", waypoint=waypoint.tolist())
    return Primitive(None, "no_safe_improving_native_step", waypoint=waypoint.tolist())


def save_map(path, grid, frontiers, camera_xy, target=None, route=(), prompt_points=()):
    """Small top-down PNG: X right, Y up, with occupancy/SV/path overlays."""
    colors = np.full((*grid.free.shape, 3), (70, 70, 78), dtype=np.uint8)
    colors[grid.free] = (175, 185, 190)
    colors[grid.explored] = (235, 239, 241)
    heat = grid.semantic / max(float(grid.semantic.max()), 1.0)
    alpha = (0.5 * heat)[..., None]
    colors = ((1 - alpha) * colors + alpha * np.array([245, 185, 60])).astype(np.uint8)
    colors[grid.occupied] = (20, 20, 25)
    image = Image.fromarray(np.flip(colors.transpose(1, 0, 2), axis=0).copy())
    draw = ImageDraw.Draw(image)

    def pixel(xy):
        cell = (np.asarray(xy)[:2] - grid.origin[:2]) / grid.voxel_size
        return float(cell[0]), float(grid.free.shape[1] - 1 - cell[1])

    def dot(xy, color, radius):
        x, y = pixel(xy)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    if len(route) > 1:
        draw.line([pixel(point) for point in route], fill=(70, 120, 255), width=2)
    for frontier in frontiers:
        center = grid.cell_to_world(frontier.cell)
        dot(center, (255, 135, 20), 1)
        draw.line([pixel(center), pixel(center + frontier.normal * 0.35)], fill=(255, 135, 20))
    for point in prompt_points:
        dot(point, (160, 80, 220), 2)
    if target is not None:
        dot(target["xy"], (255, 50, 55), 3)
    dot(camera_xy, (20, 210, 100), 3)
    scale = min(3.0, 512 / max(image.size))
    image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (max(360, image.width), image.height + 38), "white")
    canvas.paste(image, (0, 0))
    legend = ImageDraw.Draw(canvas)
    legend.text((4, image.height + 3), "Green camera | Red target | Orange frontiers", fill="black")
    legend.text((4, image.height + 19), "Blue path | Gold SV | Black occupied | Gray unknown", fill="black")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


class ExploreEQASelector(BaseSelector):
    name = "explore_eqa"
    replaces_stop = False

    def __init__(self, map_config=None, tau_lsv=TAU_LSV, tau_gsv=TAU_GSV):
        self.map_config = map_config or MapConfig()
        self.tau_lsv, self.tau_gsv = tau_lsv, tau_gsv
        self.reset({})

    def reset(self, episode: dict) -> None:
        seed = episode.get("seed", 0)
        if not isinstance(seed, (int, np.integer)):
            # A non-integer seed is mapped to an integer deterministically.
            seed = int.from_bytes(hashlib.sha256(str(seed).encode("utf-8")).digest()[:8], "little")
        self.rng = np.random.default_rng(int(seed) % (2 ** 64))
        self.map = TSDFMap(self.map_config)
        self.target = None
        self.completed = []

    def _available_frontiers(self, frontiers, grid, excluded):
        def available(frontier):
            xy = grid.cell_to_world(frontier.cell)
            return not any(np.linalg.norm(xy - previous["xy"]) < 0.5
                           and np.dot(frontier.normal, previous["normal"]) > 0.5
                           for previous in self.completed + excluded)
        return [frontier for frontier in frontiers if available(frontier)]

    def select(self, ctx: RoundContext) -> Decision:
        started = time.perf_counter()
        if not any(action in CAMERA_ACTIONS for action in ctx.actions):
            raise ValueError("Explore-EQA cannot select a physical task command")
        work_dir = Path(ctx.work_dir) / "explore_eqa"
        work_dir.mkdir(parents=True, exist_ok=True)
        stem = f"step_{ctx.step:03d}"
        capture_started = time.perf_counter()
        capture = ctx.sim.capture_rgbd(work_dir / (stem + "_rgbd"))
        capture_seconds = time.perf_counter() - capture_started
        # The capture may name its RGB and depth products with or without a
        # "_path" suffix. Accept both spellings without consulting the payload.
        rgb_path = Path(capture.get("rgb", capture.get("rgb_path", ctx.image_path)))
        depth_source = capture.get("depth_linear", capture.get("depth_linear_path", capture.get("depth_path")))
        if depth_source is None:
            raise ValueError("capture_rgbd must supply depth_linear (.npy path or array)")
        depth = np.load(depth_source, allow_pickle=False) if isinstance(depth_source, (str, Path)) else np.asarray(depth_source)
        intrinsics = np.asarray(capture["intrinsics"], dtype=float)
        cam2world = np.array(capture["cam2world"], dtype=float, copy=True)
        pos, quat = ctx.sim.camera_pose()
        pos, quat = np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)
        if cam2world.shape != (4, 4) or not np.allclose(pos, cam2world[:3, 3], atol=1e-4):
            raise ValueError("RGB-D capture and native camera pose must describe the same observation")
        native_rotation = Rotation.from_quat(quat).as_matrix()
        optical_rotation = native_rotation @ np.diag([1, -1, -1])
        if np.allclose(cam2world[:3, :3], optical_rotation, atol=1e-4):
            capture_convention = "optical"
        elif np.allclose(cam2world[:3, :3], native_rotation, atol=1e-4):
            # The capture may report native rather than optical camera axes.
            # The current native pose makes these two cases unambiguous.
            cam2world[:3, :3] = optical_rotation
            capture_convention = "native"
        else:
            raise ValueError("RGB-D camera rotation does not match the current optical or native pose")
        integrated = self.map.integrate(depth, intrinsics, cam2world)
        grid = self.map.projection(pos[2])
        start_cell = grid.world_to_cell(pos)
        reachable = reachable_free(grid, start_cell)
        semantic = score_view(ctx.reader, ctx.question, rgb_path, depth, intrinsics, cam2world, grid,
                              self.rng, work_dir / (stem + "_markers.png"), reachable,
                              self.tau_lsv, self.tau_gsv)
        if semantic.calls:
            self.map.update_semantics(semantic.points[:, :2], semantic.values)
            grid = self.map.projection(pos[2])
        frontiers = find_frontiers(grid, reachable)
        probabilities, scores = frontier_distribution(frontiers, grid)
        status = "kept" if self.target is not None else "new"
        route, excluded, attempts, sampling = [], [], [], []
        primitive = Primitive(None, "no_frontiers")
        for _ in range(3):
            if self.target is None:
                candidates = self._available_frontiers(frontiers, grid, excluded)
                frontier, sampled_probabilities, sampled_scores = sample_frontier(candidates, grid, self.rng)
                if frontier is None:
                    break
                sampling.append([
                    {"xy": grid.cell_to_world(candidate.cell).tolist(),
                     "probability": float(probability), "log_weight": float(score),
                     "selected": candidate is frontier}
                    for candidate, probability, score in zip(candidates, sampled_probabilities, sampled_scores)
                ])
                self.target = {"xy": grid.cell_to_world(frontier.cell), "normal": frontier.normal.copy()}
            target_cell = grid.world_to_cell(self.target["xy"])
            path = shortest_path(grid, start_cell, target_cell)
            route = grid.cell_to_world(path).tolist() if path else []
            primitive = compile_primitive(ctx.sim, pos, quat, ctx.actions, route, self.target["normal"], grid)
            if primitive.action is not None:
                break
            attempts.append(primitive.reason)
            if primitive.reached:
                self.completed.append(self.target)
            else:
                excluded.append(self.target)
            self.target = None
            status = "replanned"
        if primitive.action is None:
            # With no useful frontier, another view may expose one. This is an
            # ordinary counted camera turn; it does not stop or execute a task.
            action = next((value for value in ("turn_left", "turn_right", "turn_up", "turn_down") if value in ctx.actions), None)
            if action is None:
                raise RuntimeError("No reachable frontier or available camera turn")
            primitive = Primitive(action, "scan_for_frontiers")
            route = []
            status = "scan"
        map_path = work_dir / (stem + "_map.png")
        save_map(map_path, grid, frontiers, pos[:2], self.target, route, semantic.points)
        notes = {
            "target": None if self.target is None else {key: value.tolist() for key, value in self.target.items()},
            "target_status": status, "primitive_reason": primitive.reason, "primitive_count": 1,
            "waypoint": primitive.waypoint, "path_xy": route, "planning_attempts": attempts,
            "sampling_attempts": sampling,
            "frontiers": [{"cell": list(frontier.cell), "xy": grid.cell_to_world(frontier.cell).tolist(),
                           "normal": frontier.normal.tolist(), "cells": len(frontier.cells),
                           "probability": float(probability), "log_weight": float(score)}
                          for frontier, probability, score in zip(frontiers, probabilities, scores)],
            "semantic": semantic.notes, "map_path": str(map_path), "map_bounds": self.map.bounds.tolist(),
            "voxel_size": self.map.voxel_size, "integrated_voxels": integrated,
            "normal_distance": 3.0, "capture_convention": capture_convention,
        }
        return Decision(action=primitive.action, cost={
            "candidate_renders": 0, "rgbd_captures": 1,
            "scoring_calls": semantic.calls, "semantic_calls": semantic.calls,
            "semantic_seconds": semantic.seconds, "capture_seconds": capture_seconds,
            "seconds": time.perf_counter() - started,
        }, notes=notes)


# Both entry points are available for the shared selector registry.
Selector = ExploreEQASelector
