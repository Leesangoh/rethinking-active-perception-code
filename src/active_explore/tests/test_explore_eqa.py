"""CPU-only geometry, prompt, compiler, and selector contracts (no endpoints).

The selector modules are loaded under a private package alias with a local
copy of the base interface, which avoids Python's stdlib ``selectors`` name.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


SELECTORS = Path(__file__).resolve().parents[1] / "selectors"
PACKAGE = "_esi_explore_eqa_contract"
parent = types.ModuleType(PACKAGE)
parent.__path__ = [str(SELECTORS)]
sys.modules[PACKAGE] = parent
base = types.ModuleType(PACKAGE + ".base")


@dataclass
class Preview:
    action: str
    image_path: Path
    camera_pos: list[float]
    camera_quat_xyzw: list[float]
    ok: bool
    seconds: float


class SimHandle:
    def camera_pose(self):
        raise NotImplementedError

    def preview(self, action, out_path):
        raise NotImplementedError

    def capture_rgbd(self, out_dir):
        raise NotImplementedError

    def primitive_pose(self, pos, quat, action):
        raise NotImplementedError


class ReaderClient:
    def option_distribution(self, images, question, options):
        raise NotImplementedError

    def yes_probability(self, images, prompt):
        raise NotImplementedError

    def choose_letter(self, images, prompt, letters):
        raise NotImplementedError


@dataclass
class RoundContext:
    step: int
    max_steps: int
    task_name: str
    payload: dict
    question: str
    options: list[str]
    image_path: Path
    reference_image_paths: list[Path]
    history: list[dict]
    actions: list[str]
    proposed: dict | None
    sim: SimHandle
    reader: ReaderClient
    work_dir: Path


@dataclass
class Decision:
    action: str | None
    stop: bool = False
    cost: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


class Selector:
    name: str
    replaces_stop: bool = False

    def reset(self, episode: dict) -> None:
        raise NotImplementedError

    def select(self, ctx: RoundContext) -> Decision:
        raise NotImplementedError


for symbol in (Preview, SimHandle, ReaderClient, RoundContext, Decision, Selector):
    setattr(base, symbol.__name__, symbol)
sys.modules[base.__name__] = base
policy = importlib.import_module(PACKAGE + ".explore_eqa.policy")
tsdf = importlib.import_module(PACKAGE + ".explore_eqa.tsdf")
frontier = importlib.import_module(PACKAGE + ".explore_eqa.frontier")
prompts = importlib.import_module(PACKAGE + ".explore_eqa.prompts")


def native_camera_math():
    """Use the real pipeline's pure functions without importing OmniGibson."""
    tree = ast.parse((SELECTORS.parent / "pipeline.py").read_text())
    names = {"rotate_vec", "apply_camera_action"}
    constants = {"MOVE_STEP", "TURN_STEP"}
    nodes = [node for node in tree.body
             if (isinstance(node, ast.FunctionDef) and node.name in names)
             or (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets))]
    namespace = {"np": np, "Rotation": Rotation}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "native_camera_math", "exec"), namespace)
    return namespace["apply_camera_action"]


NATIVE_POSE = native_camera_math()
LEVEL = Rotation.from_euler("x", 90, degrees=True).as_quat()
SMALL_CONFIG = tsdf.MapConfig(voxel_size=0.2, room_size=10, max_range=4, height_band=0.2)


def optical_pose(pos=(0, 0, 1.5), quat=LEVEL):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(quat).as_matrix() @ np.diag([1, -1, -1])
    transform[:3, 3] = pos
    return transform


def intrinsics(width=160, height=120):
    return np.array([[width / 2, 0, (width - 1) / 2], [0, width / 2, (height - 1) / 2], [0, 0, 1.0]])


def room_depth(transform, width=160, height=120):
    """Analytic first-hit depths of a 6 x 6 x 3.5 m room, optical Z units."""
    matrix = intrinsics(width, height)
    yy, xx = np.mgrid[:height, :width]
    rays = np.stack(((xx - matrix[0, 2]) / matrix[0, 0], (yy - matrix[1, 2]) / matrix[1, 1], np.ones_like(xx)), axis=-1)
    rays = rays @ transform[:3, :3].T
    result = np.full((height, width), np.inf)
    for axis, limits in enumerate(((-3, 3), (-2, 4), (0, 3.5))):
        for bound in limits:
            distances = np.divide(bound - transform[axis, 3], rays[..., axis],
                                  out=np.full(result.shape, np.inf), where=np.abs(rays[..., axis]) > 1e-9)
            result = np.minimum(result, np.where(distances > 0, distances, np.inf))
    return result.astype(np.float32)


def open_grid(shape=(80, 80), voxel=0.1):
    free = np.ones(shape, dtype=bool)
    return tsdf.Map2D(free, np.zeros(shape, dtype=bool), free.copy(), np.zeros(shape), np.array([-4., -4., 0.]), voxel)


class TSDFTests(unittest.TestCase):
    def test_depth_plane_free_surface_and_occluded_unknown(self):
        volume = tsdf.TSDFMap(tsdf.MapConfig(max_range=5))
        volume.integrate(np.full((120, 160), 3.0), intrinsics(), optical_pose())
        grid = volume.projection(1.5)
        self.assertTrue(grid.free[tuple(grid.world_to_cell([0, 1]))])
        self.assertTrue(grid.occupied[tuple(grid.world_to_cell([0, 3]))])
        behind = tuple(grid.world_to_cell([0, 4]))
        self.assertFalse(grid.free[behind])
        self.assertFalse(grid.explored[behind])
        self.assertTrue(np.all(volume.weights[behind] == 0))
        self.assertFalse((grid.free & grid.occupied).any())
        self.assertGreater(grid.explored.sum(), 0)
        self.assertGreater(np.count_nonzero(grid.free & ~grid.explored), 0)

    def test_repeated_depth_fusion_is_weighted_average(self):
        volume = tsdf.TSDFMap(SMALL_CONFIG)
        volume.integrate(np.full((120, 160), 3.0), intrinsics(), optical_pose())
        cell = tuple(np.floor((np.array([0, 2.7, 1.5]) - volume.origin) / volume.voxel_size).astype(int))
        before = float(volume.tsdf[cell])
        world = volume.origin + (np.array(cell) + 0.5) * volume.voxel_size
        expected_second = np.clip((2.6 - world[1]) / volume.truncation, -1, 1)
        volume.integrate(np.full((120, 160), 2.6), intrinsics(), optical_pose())
        self.assertEqual(volume.weights[cell], 2)
        self.assertAlmostEqual(volume.tsdf[cell], (before + expected_second) / 2, places=6)

    def test_invalid_depth_never_fuses(self):
        depth = np.resize([0, -1, np.nan, np.inf], (60, 80))
        volume = tsdf.TSDFMap(SMALL_CONFIG)
        self.assertEqual(volume.integrate(depth, intrinsics(80, 60), optical_pose()), 0)
        self.assertFalse(volume.weights.any())
        self.assertFalse(volume.seen.any())

    def test_rigid_pose_translation_rotation_and_camera_band(self):
        quat = (Rotation.from_euler("z", 90, degrees=True) * Rotation.from_quat(LEVEL)).as_quat()
        pose = optical_pose((6, 7, 2), quat)
        volume = tsdf.TSDFMap(SMALL_CONFIG)
        volume.integrate(np.full((120, 160), 3.0), intrinsics(), pose)
        grid = volume.projection(2)
        self.assertTrue(grid.free[tuple(grid.world_to_cell([5, 7]))])
        self.assertTrue(grid.occupied[tuple(grid.world_to_cell([3, 7]))])
        self.assertFalse(grid.free[tuple(grid.world_to_cell([6, 9]))])
        # An obstacle well above the camera does not block a flying-camera path.
        cell = tuple(grid.world_to_cell([5, 7]))
        upper = int((2.8 - volume.origin[2]) / volume.voxel_size)
        volume.weights[cell + (upper,)] = 1
        volume.tsdf[cell + (upper,)] = -1
        self.assertTrue(volume.projection(2).free[cell])

    def test_growth_preserves_world_voxels_and_semantics(self):
        volume = tsdf.TSDFMap(SMALL_CONFIG)
        volume.integrate(np.full((120, 160), 3.0), intrinsics(), optical_pose())
        volume.update_semantics([[0, 2]], [4])
        point = np.array([0.1, 2.1, 1.5])
        old = tuple(np.floor((point - volume.origin) / volume.voxel_size).astype(int))
        expected = float(volume.weights[old])
        volume.integrate(np.zeros((120, 160)), intrinsics(), optical_pose((-4, 0, 1.5)))
        new = tuple(np.floor((point - volume.origin) / volume.voxel_size).astype(int))
        self.assertEqual(volume.weights[new], expected)
        self.assertGreater(volume.semantic[new[:2]], 3)
        self.assertLess(volume.origin[0], -5)

    def test_semantic_average_and_gaussian_spread(self):
        volume = tsdf.TSDFMap(SMALL_CONFIG, bounds=[[-4, 4], [-4, 4], [0, 3.5]])
        volume.update_semantics([[0.1, 0.1]], [2])
        first = volume.semantic.copy()
        volume.update_semantics([[0.1, 0.1]], [6])
        np.testing.assert_allclose(volume.semantic, 2 * first)
        center = (20, 20)
        self.assertGreater(volume.semantic[center], volume.semantic[27, 20])
        self.assertGreater(volume.semantic[27, 20], 0)
        self.assertLess(volume.semantic[27, 20], 1)

    def test_bad_calibration_fails_explicitly(self):
        volume = tsdf.TSDFMap(SMALL_CONFIG)
        transform = optical_pose()
        transform[0, 0] = 3
        with self.assertRaisesRegex(ValueError, "rigid"):
            volume.integrate(np.ones((20, 20)), intrinsics(20, 20), transform)

    def test_camera_clearance_never_erases_a_measured_obstacle(self):
        volume = tsdf.TSDFMap(SMALL_CONFIG)
        volume.integrate(np.full((120, 160), 0.3), intrinsics(), optical_pose())
        grid = volume.projection(1.5)
        cell = tuple(grid.world_to_cell([0.1, 0.3]))
        self.assertTrue(grid.occupied[cell])
        self.assertFalse(grid.free[cell])


class FrontierTests(unittest.TestCase):
    def boundary(self):
        grid = open_grid(shape=(50, 50), voxel=0.1)
        grid.explored[25:] = False
        return grid

    def test_frontiers_cluster_and_point_toward_unknown(self):
        grid = self.boundary()
        frontiers = frontier.find_frontiers(grid)
        self.assertGreater(len(frontiers), 1)
        for candidate in frontiers:
            self.assertEqual(candidate.cell[0], 24)
            self.assertGreater(candidate.normal[0], 0.99)
            self.assertAlmostEqual(np.linalg.norm(candidate.normal), 1)
            self.assertTrue(grid.free[candidate.cell])
        grid.occupied[25:] = True
        self.assertFalse(frontier.frontier_mask(grid).any())

    def test_observed_walled_room_has_no_frontiers(self):
        grid = open_grid(shape=(20, 20))
        grid.occupied[[0, -1], :] = True
        grid.occupied[:, [0, -1]] = True
        grid.free[grid.occupied] = False
        grid.explored[grid.occupied] = False
        self.assertEqual(frontier.find_frontiers(grid), [])

    def test_three_meter_normal_and_paper_weights(self):
        grid = open_grid(shape=(70, 70))
        first = frontier.Frontier((10, 10), np.array([[10, 10]]), np.array([1., 0.]))
        second = frontier.Frontier((10, 50), np.array([[10, 50]]), np.array([1., 0.]))
        cells = frontier.normal_cells(first, grid)
        np.testing.assert_array_equal(cells[-1], [40, 10])
        grid.semantic[first.cell] = 0.4
        grid.semantic[cells[:, 0], cells[:, 1]] = 0.8
        probabilities, scores = frontier.frontier_distribution([first, second], grid)
        np.testing.assert_allclose(scores, [1.2, 0])
        np.testing.assert_allclose(probabilities, np.exp(scores) / np.exp(scores).sum())
        # Beyond the 3 m extension must not affect the weight.
        grid.semantic[41, 10] = 1e6
        np.testing.assert_allclose(frontier.frontier_distribution([first, second], grid)[0], probabilities)

    def test_sampling_is_seeded_and_overflow_safe(self):
        grid = self.boundary()
        candidates = frontier.find_frontiers(grid)
        def sample(seed):
            rng = np.random.default_rng(seed)
            return [frontier.sample_frontier(candidates, grid, rng)[0].cell for _ in range(25)]
        self.assertEqual(sample(7), sample(7))
        self.assertNotEqual(sample(7), sample(8))
        grid.semantic[:] = 1e6
        probabilities, _ = frontier.frontier_distribution(candidates, grid)
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(probabilities.sum(), 1)

    def test_normal_at_edge_does_not_wrap_or_repeat_edge(self):
        grid = open_grid(shape=(12, 12))
        candidate = frontier.Frontier((10, 6), np.array([[10, 6]]), np.array([1., 0.]))
        np.testing.assert_array_equal(frontier.normal_cells(candidate, grid), [[11, 6]])

    def test_path_routes_around_wall_and_never_cuts_corners(self):
        grid = open_grid(shape=(30, 30))
        grid.free[15, :25] = False
        path = frontier.shortest_path(grid, (5, 5), (25, 5))
        self.assertGreater(len(path), 35)
        self.assertTrue(all(grid.free[cell] for cell in path))
        self.assertGreaterEqual(max(cell[1] for cell in path), 25)
        corner = open_grid(shape=(2, 2))
        corner.free[0, 1] = corner.free[1, 0] = False
        self.assertEqual(frontier.shortest_path(corner, (0, 0), (1, 1)), [])
        self.assertFalse(corner.segment_free(corner.cell_to_world([0, 0]), corner.cell_to_world([1, 1])))

    def test_disconnected_free_region_is_not_reachable(self):
        grid = open_grid(shape=(10, 10))
        grid.free[5, :] = False
        reachable = frontier.reachable_free(grid, [1, 1])
        self.assertFalse(reachable[6:].any())
        self.assertTrue(reachable[:5].all())


class PromptTests(unittest.TestCase):
    def test_three_visible_free_markers_and_original_unchanged(self):
        pose = optical_pose()
        depth = room_depth(pose)
        volume = tsdf.TSDFMap(SMALL_CONFIG)
        volume.integrate(depth, intrinsics(), pose)
        grid = volume.projection(1.5)
        points, pixels = prompts.visible_prompt_points(grid, depth, intrinsics(), pose, np.random.default_rng(5))
        self.assertEqual(len(points), 3)
        self.assertTrue(grid.free[tuple(grid.world_to_cell(points[:, :2]).T)].all())
        reprojection, z = tsdf.project_points(points, intrinsics(), pose)
        np.testing.assert_allclose(pixels, reprojection)
        uv = np.rint(pixels).astype(int)
        self.assertTrue((z < depth[uv[:, 1], uv[:, 0]]).all())
        self.assertTrue((np.diff(pixels[:, 0]) >= 0).all())
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "original.png"
            output = Path(directory) / "markers.png"
            Image.new("RGB", (160, 120), (95, 100, 105)).save(original)
            before = original.read_bytes()
            prompts.draw_markers(original, pixels, output)
            self.assertEqual(original.read_bytes(), before)
            with Image.open(output) as annotated:
                array = np.asarray(annotated)
                for x, y in uv:
                    patch = array[y-6:y+7, x-6:x+7]
                    self.assertTrue((patch == 0).all(axis=2).any())
                    self.assertTrue((patch == 230).all(axis=2).any())

    def test_occluded_points_and_invalid_depth_are_not_prompted(self):
        grid = open_grid()
        points, _ = prompts.visible_prompt_points(grid, np.full((120, 160), 0.1), intrinsics(), optical_pose(), np.random.default_rng(0))
        self.assertEqual(len(points), 0)
        points, _ = prompts.visible_prompt_points(grid, np.full((120, 160), np.nan), intrinsics(), optical_pose(), np.random.default_rng(0))
        self.assertEqual(len(points), 0)

    def test_farthest_sampling_covers_extremes_and_is_seeded(self):
        points = np.column_stack((np.arange(40), np.zeros(40)))
        first = prompts.farthest_sample(points, 3, np.random.default_rng(4))
        second = prompts.farthest_sample(points, 3, np.random.default_rng(4))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(set(first)), 3)
        self.assertGreater(np.ptp(points[first, 0]), 25)

    def test_semantic_equation_and_invalid_reader_responses(self):
        lsv, values = prompts.semantic_values([0.2, 0.3, 0.5], 0.7)
        np.testing.assert_allclose(values, np.exp(3 * lsv + 3 * 0.7))
        for distribution, yes in (([0, 0, 0], 0.5), ([np.nan, 0, 1], 0.5), ([1, 0], 0.5), ([1, 0, 0], 1.1)):
            with self.subTest(distribution=distribution, yes=yes), self.assertRaises(ValueError):
                prompts.semantic_values(distribution, yes)


class FakeSim(SimHandle):
    def __init__(self, position=(0., 0., 1.5), quat=LEVEL):
        self.pos, self.quat = np.asarray(position), quat.copy()
        self.captures = 0
        self.pose_queries = []

    def camera_pose(self):
        return self.pos.copy(), self.quat.copy()

    def primitive_pose(self, pos, quat, action):
        self.pose_queries.append(action)
        if action not in policy.CAMERA_ACTIONS:
            raise AssertionError("Physical command sent to primitive compiler")
        return NATIVE_POSE(pos, quat, action)

    def capture_rgbd(self, out_dir):
        self.captures += 1
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path, depth_path = out_dir / "rgb.png", out_dir / "depth_linear.npy"
        Image.new("RGB", (160, 120), (80, 100, 120)).save(image_path)
        transform = optical_pose(self.pos, self.quat)
        np.save(depth_path, room_depth(transform))
        return {"rgb": image_path, "depth_linear": depth_path, "intrinsics": intrinsics(), "cam2world": transform}

    def preview(self, action, out_path):
        raise AssertionError("Explore-EQA must not render candidates")


class FakeReader(ReaderClient):
    def __init__(self):
        self.calls = []

    def choose_letter(self, images, prompt, letters):
        self.calls.append(("lsv", images, prompt, letters))
        assert letters == ["A", "B", "C"]
        assert all(Path(image).exists() for image in images)
        return [0.2, 0.5, 0.3]

    def yes_probability(self, images, prompt):
        self.calls.append(("gsv", images, prompt))
        return 0.7

    def option_distribution(self, images, question, options):
        raise AssertionError("Explore-EQA must keep the benchmark loop's stop and answer logic")


class CompilerTests(unittest.TestCase):
    def compile(self, pos, quat, path, normal=(0., 1.), grid=None, actions=policy.CAMERA_ACTIONS):
        return policy.compile_primitive(FakeSim(), pos, quat, actions, path, normal, grid or open_grid())

    def test_levels_pitch_before_turning_or_translating(self):
        quat = Rotation.from_euler("x", 60, degrees=True).as_quat()
        result = self.compile([0, 0, 1.5], quat, [[0, 0], [0.5, 0]])
        self.assertEqual(result.action, "turn_up")
        self.assertEqual(result.reason, "level_pitch")

    def test_turn_then_translate_uses_exact_native_steps(self):
        sim = FakeSim()
        actions = []
        for _ in range(15):
            pos, quat = sim.camera_pose()
            result = self.compile(pos, quat, [[0, 0], [0.5, 0]], normal=(1, 0))
            if result.reached:
                break
            self.assertIsNotNone(result.action)
            before = sim.pos.copy()
            sim.pos, sim.quat = NATIVE_POSE(pos, quat, result.action)
            if result.action.startswith("move_"):
                self.assertAlmostEqual(np.linalg.norm(sim.pos - before), 0.25)
            actions.append(result.action)
        self.assertEqual(actions[:6], ["turn_right"] * 6)
        self.assertEqual(actions[6:], ["move_forward"] * 2)
        np.testing.assert_allclose(sim.pos, [0.5, 0, 1.5], atol=1e-6)
        self.assertTrue(result.reached)

    def test_pitch_rounding_does_not_oscillate(self):
        quat = Rotation.from_euler("x", 88, degrees=True).as_quat()
        self.assertEqual(self.compile([0, 0, 1.5], quat, [[0, 0], [0, 0.5]]).action, "move_forward")

    def test_frontier_normal_controls_final_orientation(self):
        result = self.compile([0, 0, 1.5], LEVEL, [[0, 0]], normal=(-1, 0))
        self.assertEqual(result.action, "turn_left")
        self.assertEqual(result.reason, "face_frontier")

    def test_native_translation_cannot_cross_unknown_or_obstacle(self):
        grid = open_grid()
        grid.free[39:42, 42] = False
        result = self.compile([0, 0, 1.5], LEVEL, [[0, 0], [0, 0.4]], grid=grid)
        self.assertIsNone(result.action)
        self.assertFalse(result.reached)

    def test_restricted_menu_never_uses_physical_command(self):
        result = self.compile([0, 0, 1.5], LEVEL, [[0, 0], [0, 0.5]], actions=["move_forward", "pick up cup"])
        self.assertEqual(result.action, "move_forward")
        with self.assertRaises(ValueError):
            self.compile([0, 0, 1.5], LEVEL, [[0, 0]], actions=["pick up cup"])

    def test_step_sizes_come_from_simhandle_not_compiler_constants(self):
        class DoubleStepSim(FakeSim):
            def primitive_pose(self, pos, quat, action):
                position, orientation = NATIVE_POSE(pos, quat, action)
                return NATIVE_POSE(position, orientation, action)
        sim = DoubleStepSim()
        actions = []
        for _ in range(5):
            result = policy.compile_primitive(sim, sim.pos, sim.quat, policy.CAMERA_ACTIONS,
                                              [[0, 0], [0.5, 0]], [1, 0], open_grid())
            if result.reached:
                break
            actions.append(result.action)
            sim.pos, sim.quat = sim.primitive_pose(sim.pos, sim.quat, result.action)
        self.assertEqual(actions, ["turn_right"] * 3 + ["move_forward"])
        self.assertTrue(result.reached)


class PolicyTests(unittest.TestCase):
    def context(self, directory, sim=None, reader=None, step=0):
        return RoundContext(step, 30, "test_task", {"_ground_truth": "do not use"},
                            "Where is the cup?", ["A", "B"], Path(directory) / "current.png", [], [],
                            list(policy.CAMERA_ACTIONS) + ["pick up cup"], {"action": "pick up cup"},
                            sim or FakeSim(), reader or FakeReader(), Path(directory))

    def test_full_select_records_calls_map_and_one_camera_primitive(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = self.context(directory)
            selector = policy.ExploreEQASelector(SMALL_CONFIG)
            selector.reset({"seed": 7})
            pos, quat = ctx.sim.camera_pose()
            decision = selector.select(ctx)
            self.assertIsInstance(decision, Decision)
            self.assertFalse(selector.replaces_stop)
            self.assertFalse(decision.stop)
            self.assertIn(decision.action, policy.CAMERA_ACTIONS)
            self.assertEqual(ctx.sim.captures, 1)
            np.testing.assert_array_equal(ctx.sim.pos, pos)
            np.testing.assert_array_equal(ctx.sim.quat, quat)
            self.assertEqual(decision.cost["candidate_renders"], 0)
            self.assertEqual(decision.cost["scoring_calls"], 2)
            self.assertEqual(len(ctx.reader.calls), 2)
            self.assertGreaterEqual(decision.cost["seconds"], decision.cost["semantic_seconds"])
            self.assertEqual(decision.notes["primitive_count"], 1)
            self.assertTrue(decision.notes["frontiers"])
            with Image.open(decision.notes["map_path"]) as image:
                self.assertEqual(image.format, "PNG")
                self.assertLessEqual(image.width, 512)
            self.assertIn("Where is the cup?", ctx.reader.calls[0][2])
            self.assertNotEqual(ctx.reader.calls[0][1], ctx.reader.calls[1][1])
            for sampling in decision.notes["sampling_attempts"]:
                self.assertEqual(sum(item["selected"] for item in sampling), 1)
                self.assertAlmostEqual(sum(item["probability"] for item in sampling), 1)
            json.dumps({"notes": decision.notes, "cost": decision.cost}, allow_nan=False)

    def test_target_persists_and_reset_is_seeded_and_clears_state(self):
        with tempfile.TemporaryDirectory() as directory:
            selector = policy.ExploreEQASelector(SMALL_CONFIG)
            ctx = self.context(directory)
            selector.reset({"seed": "question-7"})
            first = selector.select(ctx)
            second = selector.select(ctx)
            self.assertEqual(first.action, second.action)
            self.assertEqual(first.notes["target"], second.notes["target"])
            self.assertEqual(second.notes["target_status"], "kept")
            self.assertTrue(selector.map.weights.any())
            selector.reset({"seed": "question-7"})
            self.assertIsNone(selector.target)
            self.assertEqual(selector.completed, [])
            self.assertFalse(selector.map.weights.size)
            repeated = selector.select(ctx)
            self.assertEqual(first.action, repeated.action)
            self.assertEqual(first.notes["target"], repeated.notes["target"])
            self.assertEqual(first.notes["semantic"]["prompt_pixels"], repeated.notes["semantic"]["prompt_pixels"])

    def test_multiple_executed_rounds_use_updated_rgbd_and_stay_in_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            selector = policy.ExploreEQASelector(SMALL_CONFIG)
            selector.reset({"seed": 5})
            ctx = self.context(directory)
            for step in range(8):
                ctx.step = step
                decision = selector.select(ctx)
                self.assertIn(decision.action, policy.CAMERA_ACTIONS)
                self.assertFalse(decision.stop)
                ctx.sim.pos, ctx.sim.quat = NATIVE_POSE(ctx.sim.pos, ctx.sim.quat, decision.action)
                self.assertTrue(Path(decision.notes["map_path"]).exists())
            self.assertEqual(ctx.sim.captures, 8)
            self.assertEqual(len(list((Path(directory) / "explore_eqa").glob("*_map.png"))), 8)

    def test_no_three_markers_skips_model_calls_and_does_not_stop(self):
        class BlankSim(FakeSim):
            def capture_rgbd(self, out_dir):
                capture = super().capture_rgbd(out_dir)
                np.save(capture["depth_linear"], np.zeros((120, 160)))
                return capture
        with tempfile.TemporaryDirectory() as directory:
            ctx = self.context(directory, sim=BlankSim())
            decision = policy.ExploreEQASelector(SMALL_CONFIG).select(ctx)
            self.assertEqual(decision.cost["scoring_calls"], 0)
            self.assertEqual(ctx.reader.calls, [])
            self.assertIn("skipped", decision.notes["semantic"])
            self.assertFalse(decision.stop)

    def test_unreachable_target_is_replanned(self):
        with tempfile.TemporaryDirectory() as directory:
            selector = policy.ExploreEQASelector(SMALL_CONFIG)
            selector.target = {"xy": np.array([100., 100.]), "normal": np.array([1., 0.])}
            decision = selector.select(self.context(directory))
            self.assertIn("no_free_path", decision.notes["planning_attempts"])
            self.assertNotEqual(decision.notes["target"]["xy"], [100, 100])

    def test_no_camera_actions_rejected_before_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = self.context(directory)
            ctx.actions = ["pick up cup"]
            with self.assertRaises(ValueError):
                policy.ExploreEQASelector(SMALL_CONFIG).select(ctx)
            self.assertEqual(ctx.sim.captures, 0)

    def test_native_capture_axes_and_path_aliases_match_optical_capture(self):
        class NativeFrameSim(FakeSim):
            def capture_rgbd(self, out_dir):
                result = super().capture_rgbd(out_dir)
                result["cam2world"][:3, :3] = Rotation.from_quat(self.quat).as_matrix()
                self.captured_transform = result["cam2world"]
                result["rgb_path"] = result.pop("rgb")
                result["depth_linear_path"] = result.pop("depth_linear")
                return result
        with tempfile.TemporaryDirectory() as directory:
            optical = policy.ExploreEQASelector(SMALL_CONFIG)
            native = policy.ExploreEQASelector(SMALL_CONFIG)
            optical_ctx = self.context(Path(directory) / "optical")
            native_ctx = self.context(Path(directory) / "native", sim=NativeFrameSim())
            expected, actual = optical.select(optical_ctx), native.select(native_ctx)
            self.assertEqual(actual.notes["capture_convention"], "native")
            self.assertEqual(expected.notes["capture_convention"], "optical")
            self.assertEqual(actual.action, expected.action)
            self.assertEqual(actual.notes["target"], expected.notes["target"])
            np.testing.assert_array_equal(native.map.tsdf, optical.map.tsdf)
            np.testing.assert_allclose(native_ctx.sim.captured_transform[:3, :3], Rotation.from_quat(LEVEL).as_matrix())

    def test_mismatched_capture_rotation_fails_before_semantic_calls(self):
        class WrongFrameSim(FakeSim):
            def capture_rgbd(self, out_dir):
                result = super().capture_rgbd(out_dir)
                result["cam2world"][:3, :3] = Rotation.from_euler("z", 20, degrees=True).as_matrix()
                return result
        with tempfile.TemporaryDirectory() as directory:
            ctx = self.context(directory, sim=WrongFrameSim())
            with self.assertRaisesRegex(ValueError, "rotation"):
                policy.ExploreEQASelector(SMALL_CONFIG).select(ctx)
            self.assertEqual(ctx.reader.calls, [])

    def test_no_frontiers_returns_one_scan_action_without_stopping(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(policy, "find_frontiers", return_value=[]):
            decision = policy.ExploreEQASelector(SMALL_CONFIG).select(self.context(directory))
            self.assertEqual(decision.action, "turn_left")
            self.assertEqual(decision.notes["target_status"], "scan")
            self.assertIsNone(decision.notes["target"])
            self.assertFalse(decision.stop)


if __name__ == "__main__":
    unittest.main()
