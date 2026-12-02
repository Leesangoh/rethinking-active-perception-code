"""CPU-only selector math and reversible simulator adapter contracts."""
from copy import deepcopy
from contextlib import nullcontext
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import selector_runtime as runtime
from esi_selectors.base import Preview, RoundContext
from esi_selectors.entropy_lookahead import observation_images
from esi_selectors.sim import SimHandle


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = self.root / "step_001.png"
        self.image.write_bytes(b"fake image")

    def context(self, actions=None, reader=None, sim=None, **kwargs):
        values = dict(step=1, max_steps=30, task_name="test", payload={}, question="Question?",
                      options=["yes", "no"], image_path=self.image, reference_image_paths=[], history=[],
                      actions=actions or ["turn_left", "turn_right"], proposed=None,
                      sim=sim, reader=reader, work_dir=self.root)
        values.update(kwargs)
        return RoundContext(**values)

    def test_random_question_seed_is_stable_and_episode_local(self):
        sequence = []
        for seed in (481, 481, 482):
            selector = runtime.selectors.get_selector("random")
            selector.reset({"seed": seed})
            random.seed(seed + 100)
            sequence.append([selector.select(self.context(actions=["turn_left", "pickup", "pour"])).action
                             for _ in range(50)])
        self.assertEqual(sequence[0], sequence[1])
        self.assertNotEqual(sequence[0], sequence[2])
        self.assertEqual(set(sequence[0]), {"turn_left", "pickup", "pour"})

    def test_reset_uses_question_key_not_order_or_answer(self):
        task = SimpleNamespace(TASK_NAME="test", scene_room=lambda p: ("s", "r"),
                               question_id=lambda p, path: p["id"])
        selector = Mock()
        for answer in ("yes", "no"):
            runtime.reset(selector, SimpleNamespace(TURN_STEP=15), task,
                          {"id": "q", "_ground_truth": answer}, {}, self.root / "q.json", self.root)
        calls = selector.reset.call_args_list
        self.assertEqual(calls[0][0][0]["seed"], calls[1][0][0]["seed"])

    def test_fixed_scan_complete_sweep_pitch_translation_and_repeat(self):
        selector = runtime.selectors.get_selector("fixed_scan")
        selector.reset({"turn_step": 15})
        expected = ["turn_right"] * 24 + ["turn_up", "turn_down", "move_forward", "move_right",
                                          "move_backward", "move_left", "move_up", "move_down"]
        ctx = self.context(actions=list(set(expected)))
        self.assertEqual([selector.select(ctx).action for _ in range(64)], expected * 2)
        selector.reset({"turn_step": 30})
        self.assertEqual([selector.select(ctx).action for _ in range(13)], ["turn_right"] * 12 + ["turn_up"])
        selector.reset({})
        self.assertEqual(selector.select(self.context(actions=["turn_up"])).action, "turn_up")

    def lookahead(self, posteriors, actions=None, lam="10", physical_cost="1", step=1):
        reader = SimpleNamespace(option_distribution=Mock(side_effect=posteriors))
        sim = SimpleNamespace(preview=Mock(side_effect=lambda a, p: Preview(a, p, [0, 0, 0], [0, 0, 0, 1], True, .2)))
        selector = runtime.selectors.get_selector("entropy_lookahead")
        with patch.dict(os.environ, {"ESI_LOOKAHEAD_LAMBDA": lam, "ESI_LOOKAHEAD_PHYSICAL_COST": physical_cost}):
            selector.reset({})
        decision = selector.select(self.context(actions=actions, reader=reader, sim=sim, step=step))
        return decision, reader, sim

    def test_entropy_score_and_bayes_stop_have_distinct_objectives(self):
        decision, reader, sim = self.lookahead([[.5, .5], [.65, .35], [.95, .05]])
        self.assertFalse(decision.stop)
        self.assertEqual(decision.action, "turn_right")
        self.assertAlmostEqual(decision.notes["stop_risk"], 5)
        self.assertAlmostEqual(decision.notes["continuation_risk"], 1.5)
        self.assertEqual(decision.cost["candidate_renders"], 2)
        self.assertEqual(decision.cost["scoring_calls"], 3)
        self.assertAlmostEqual(decision.cost["render_seconds"], .4)
        self.assertGreaterEqual(decision.cost["seconds"], 0)
        self.assertEqual(sim.preview.call_count, 2)
        self.assertEqual(reader.option_distribution.call_args_list[1][0][0][0], self.image)

    def test_physical_cost_can_change_action_and_stop(self):
        low, _, _ = self.lookahead([[.5, .5], [.9, .1], [1, 0]], actions=["turn_left", "pickup"])
        high, _, _ = self.lookahead([[.5, .5], [.9, .1], [1, 0]], actions=["turn_left", "pickup"], physical_cost="5")
        self.assertEqual(low.action, "pickup")
        self.assertEqual(high.action, "turn_left")
        stopped, _, _ = self.lookahead([[.9, .1], [.9, .1], [.9, .1]])
        self.assertTrue(stopped.stop)
        self.assertIsNone(stopped.action)

    def test_bayes_equality_and_round_30_force_stop(self):
        stopped, _, _ = self.lookahead([[.5, .5], [1, 0], [1, 0]], lam="2")
        self.assertTrue(stopped.stop)
        stopped, reader, sim = self.lookahead([], step=30)
        self.assertTrue(stopped.stop)
        reader.option_distribution.assert_not_called()
        sim.preview.assert_not_called()

    def test_invalid_lambda_does_not_silently_pick_a_test_value(self):
        for env in ({}, {"ESI_LOOKAHEAD_LAMBDA": "nan"}, {"ESI_LOOKAHEAD_LAMBDA": "-1"}):
            with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
                runtime.selectors.get_selector("entropy_lookahead").reset({})

    def test_failed_candidate_is_logged_without_scoring_its_image(self):
        selector = runtime.selectors.get_selector("entropy_lookahead")
        with patch.dict(os.environ, {"ESI_LOOKAHEAD_LAMBDA": "10"}):
            selector.reset({})
        sim = SimpleNamespace(preview=lambda a, p: Preview(a, p, [], [], a == "turn_right", .1))
        reader = SimpleNamespace(option_distribution=Mock(side_effect=[[.5, .5], [.99, .01]]))
        result = selector.select(self.context(sim=sim, reader=reader))
        self.assertEqual(result.action, "turn_right")
        self.assertEqual(result.cost["scoring_calls"], 2)
        self.assertFalse(result.notes["candidates"][0]["ok"])

    def test_reader_window_retains_references_and_current_with_28_image_cap(self):
        refs, history = [], []
        for step in range(10):
            paths = [self.root / f"{step}_{i}.png" for i in range(8)]
            for path in paths:
                path.touch()
            history.append({"step": step, "image": paths[0].name, "extra_image_paths": list(map(str, paths[1:]))})
        ref = self.root / "reference.png"
        ref.touch()
        ctx = self.context(history=history, reference_image_paths=[ref])
        paths = observation_images(ctx, self.root / "candidate.png")
        self.assertEqual(len(paths), 28)
        self.assertEqual(paths[0], ref)
        self.assertEqual(paths[-2:], [self.image, self.root / "candidate.png"])
        self.assertTrue(all(int(p.name.split("_")[0]) >= 5 for p in paths[1:-2]))

    def test_registry_is_lazy_and_does_not_replace_stdlib_selectors(self):
        import selectors
        self.assertTrue(hasattr(selectors, "DefaultSelector"))
        self.assertEqual(set(runtime.selectors.REGISTRY),
                         {"random", "fixed_scan", "entropy_lookahead", "explore_eqa", "vg_avs"})
        with self.assertRaises(ValueError):
            runtime.selectors.get_selector("missing")
        # Script startup finds our package before stdlib; subprocess must still work.
        result = subprocess.run([sys.executable, "-c", "import selectors, subprocess; "
                                 "assert hasattr(selectors, 'DefaultSelector'); "
                                 "assert selectors.get_selector('random').name == 'random'"],
                                cwd=str(Path(__file__).resolve().parents[1]), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class Tensor(np.ndarray):
    def clone(self):
        return self.copy().view(Tensor)


class SimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pos, self.quat = np.array([1., 2., 3.]), np.array([0., 0., 0., 1.])
        self.torch_rng = np.array([42]).view(Tensor)
        torch = SimpleNamespace(is_tensor=lambda x: isinstance(x, Tensor),
                                get_rng_state=lambda: self.torch_rng,
                                set_rng_state=lambda x: setattr(self, "torch_rng", x),
                                cuda=SimpleNamespace(is_initialized=lambda: False))
        self.camera = SimpleNamespace(get_position_orientation=lambda: (self.pos, self.quat),
                                      add_modality=Mock(), intrinsic_matrix=np.eye(3),
                                      camera_parameters={"cameraViewTransform": np.eye(4)},
                                      get_obs=lambda: ({"depth_linear": np.ones((2, 3))}, {}))
        self.world = {"position": [1, 2, 3]}
        self.sim = SimpleNamespace(_viewer_camera=self.camera,
                                   dump_state=Mock(side_effect=lambda **kw: deepcopy(self.world)),
                                   load_state=Mock(side_effect=self.load))
        self.state = {"nested": {"values": [1]}, "handle": object()}
        self.obj = SimpleNamespace(visual_only=False)
        self.env = SimpleNamespace(scene=SimpleNamespace(objects=[self.obj]), robots=[])
        self.pipeline = SimpleNamespace(og=SimpleNamespace(sim=self.sim), th=torch, _as_numpy=np.asarray,
                                        CAMERA_ACTIONS={"move_forward"}, set_camera=self.set_camera,
                                        capture_image=self.capture, execute_action=Mock(side_effect=self.execute),
                                        apply_camera_action=lambda p, q, a: (p + [0, .25, 0], q.copy()))
        self.handle = SimHandle(self.pipeline, SimpleNamespace(), self.env, {}, {"value": [0]}, self.state)

    def load(self, state, **kwargs):
        self.world = deepcopy(state)

    def set_camera(self, pos, quat):
        self.pos, self.quat = pos.copy(), quat.copy()
        random.random()
        np.random.rand()

    def capture(self, path):
        path.write_bytes(b"frame")
        return path

    def execute(self, *args, **kwargs):
        self.world["position"][0] = 99
        self.obj.visual_only = True
        self.state["nested"]["values"].append(2)
        self.state["new"] = "discard"
        self.handle.camera_info["value"].append(1)
        self.torch_rng[0] = 19
        random.random()
        np.random.rand()
        return np.ones(3), self.quat.copy(), {"handled": True, "success": True}

    def assert_roundtrip(self, action, fails=False):
        initial = deepcopy(self.world)
        state_handle = self.state["handle"]
        random.seed(21)
        np.random.seed(22)
        rng, nrng = random.getstate(), np.random.get_state()
        result = self.handle.preview(action, self.root / "candidate" / "image.png")
        self.assertEqual(result.ok, not fails)
        np.testing.assert_equal(self.pos, [1, 2, 3])
        np.testing.assert_equal(self.quat, [0, 0, 0, 1])
        self.assertEqual(self.world, initial)
        self.assertEqual(self.state, {"nested": {"values": [1]}, "handle": state_handle})
        self.assertEqual(self.handle.camera_info, {"value": [0]})
        self.assertFalse(self.obj.visual_only)
        self.assertEqual(random.getstate(), rng)
        np.testing.assert_equal(np.random.get_state()[1], nrng[1])
        np.testing.assert_equal(self.torch_rng, [42])
        return result

    def test_camera_preview_is_pure_pose_render_restore_without_physics(self):
        result = self.assert_roundtrip("move_forward")
        self.assertEqual(result.camera_pos, [1, 2.25, 3])
        self.pipeline.execute_action.assert_not_called()
        self.sim.dump_state.assert_not_called()
        self.sim.load_state.assert_not_called()

    def test_physical_preview_restores_simulator_task_data_handles_and_rng(self):
        result = self.assert_roundtrip("pickup")
        self.assertEqual(result.camera_pos, [1, 1, 1])
        self.sim.dump_state.assert_called_once_with(serialized=False)
        self.sim.load_state.assert_called_once()

    def test_render_failure_still_restores_everything(self):
        self.pipeline.capture_image = Mock(side_effect=RuntimeError("render failed"))
        self.assert_roundtrip("pickup", fails=True)

    def test_action_failure_still_restores_everything(self):
        def fail(*args, **kwargs):
            self.execute(*args, **kwargs)
            raise RuntimeError("execution failed")
        self.pipeline.execute_action.side_effect = fail
        self.assert_roundtrip("pickup", fails=True)

    def test_restore_failure_is_fatal_but_camera_and_rng_are_restored(self):
        self.sim.load_state.side_effect = RuntimeError("cannot restore")
        with self.assertRaisesRegex(RuntimeError, "cannot restore"):
            self.handle.preview("pickup", self.root / "image.png")
        np.testing.assert_equal(self.pos, [1, 2, 3])
        np.testing.assert_equal(self.torch_rng, [42])

    def test_initialized_cuda_rng_is_restored_without_initializing_cuda(self):
        states = [np.array([7]).view(Tensor)]
        self.pipeline.th.cuda = SimpleNamespace(is_initialized=lambda: True,
                                               get_rng_state_all=lambda: [state.clone() for state in states],
                                               set_rng_state_all=Mock())
        def render(path):
            states[0][0] = 8
            return self.capture(path)
        self.pipeline.capture_image = render
        self.handle.preview("move_forward", self.root / "image.png")
        restored = self.pipeline.th.cuda.set_rng_state_all.call_args[0][0]
        np.testing.assert_equal(restored[0], [7])

    def test_grasp_joint_specs_and_module_handle_are_restored(self):
        class Layer:
            def __init__(self):
                self.data = {}

            def GetPrimAtPath(self, path):
                return self.data.get(path)

        layer = Layer()
        old_path, new_path = "/robot/eef/ag_constraint", "/robot/other/ag_constraint"
        layer.data[old_path] = {"body": "old", "enabled": True}
        def copy_spec(source, source_path, dest, dest_path):
            dest.data[dest_path] = deepcopy(source.data[source_path])
            return True
        sdf = SimpleNamespace(Layer=SimpleNamespace(CreateAnonymous=Layer), CopySpec=copy_spec,
                              CreatePrimInLayer=lambda layer, path: None,
                              Path=lambda path: SimpleNamespace(GetParentPath=lambda: str(Path(path).parent)))
        def joint(path):
            return SimpleNamespace(GetPrimPath=lambda: path)
        self.sim.stage = SimpleNamespace(GetEditTarget=lambda: SimpleNamespace(GetLayer=lambda: layer),
                                         RemovePrim=lambda path: layer.data.pop(path, None),
                                         GetPrimAtPath=joint)
        self.sim.editing_usd = nullcontext
        self.sim.update_handles = Mock()
        self.env.robots = [SimpleNamespace(eef_links={
            "one": SimpleNamespace(prim_path="/robot/eef"), "two": SimpleNamespace(prim_path="/robot/other")})]
        self.handle.task_module.AG_JOINT_PRIM = joint(old_path)
        def execute(*args, **kwargs):
            layer.data[old_path] = {"body": "replacement", "enabled": False}
            layer.data[new_path] = {"body": "new"}
            self.handle.task_module.AG_JOINT_PRIM = None
            return self.execute(*args, **kwargs)
        self.pipeline.execute_action.side_effect = execute
        with patch.dict(sys.modules, {"pxr": SimpleNamespace(Sdf=sdf)}):
            self.assert_roundtrip("pickup")
        self.assertEqual(layer.data, {old_path: {"body": "old", "enabled": True}})
        self.assertEqual(self.handle.task_module.AG_JOINT_PRIM.GetPrimPath(), old_path)
        self.sim.update_handles.assert_called_once()

    def test_joint_restore_failure_still_attempts_sim_state_restore(self):
        with patch("esi_selectors.sim.GraspSnapshot") as snapshot:
            snapshot.return_value.restore.side_effect = RuntimeError("joint restore")
            with self.assertRaisesRegex(RuntimeError, "joint restore"):
                self.handle.preview("pickup", self.root / "image.png")
        self.sim.load_state.assert_called_once()
        np.testing.assert_equal(self.pos, [1, 2, 3])

    def test_rgbd_intrinsics_and_optical_camera_transform(self):
        view = np.eye(4)
        view[3, :3] = [-1, -2, -3]
        self.camera.camera_parameters["cameraViewTransform"] = view
        result = self.handle.capture_rgbd(self.root)
        self.camera.add_modality.assert_called_once_with("depth_linear")
        self.assertTrue(result["rgb_path"].exists())
        np.testing.assert_equal(np.load(result["depth_path"]), np.ones((2, 3)))
        np.testing.assert_equal(result["intrinsics"], np.eye(3))
        np.testing.assert_equal(result["cam2world"] @ [0, 0, 2, 1], [1, 2, 1, 1])


if __name__ == "__main__":
    unittest.main()
