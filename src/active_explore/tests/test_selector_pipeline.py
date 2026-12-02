"""Exercise the benchmark loop with CPU simulator/model doubles."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import selector_runtime as runtime
from esi_selectors.base import Decision


def load_pipeline():
    """Import pipeline without importing Isaac Sim, torch or cv2."""
    # Load CPU extension dependencies outside patch.dict: unloading/reimporting
    # pydantic's compiled extension is unsupported on Python 3.8.
    import models.gpt
    import scipy.spatial.transform
    import yaml

    path = Path(__file__).resolve().parents[1] / "pipeline.py"
    name = "_selector_test_pipeline"
    if name in sys.modules:
        return sys.modules[name]
    stubs = {}
    for module in ("omnigibson", "omnigibson.macros", "omnigibson.utils",
                   "omnigibson.utils.object_state_utils", "omnigibson.utils.usd_utils",
                   "torch", "cv2"):
        stubs[module] = ModuleType(module)
    stubs["omnigibson.macros"].gm = SimpleNamespace()
    stubs["omnigibson.utils.object_state_utils"].sample_kinematics = Mock()
    stubs["omnigibson.utils.usd_utils"].create_joint = Mock()
    stubs["omnigibson.utils.usd_utils"].delete_or_deactivate_prim = Mock()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class Task:
    __file__ = __file__
    TASK_NAME = "inclined_plane"
    SKIP_INITIAL_SETTLE = True
    ACTION_RESPONSE_SCHEMA = {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["move_forward", "turn_left", "put_on_slope", "stop"]}}}
    scene_room = staticmethod(lambda payload: ("scene", "room"))
    question_id = staticmethod(lambda payload, source: "q")
    initial_camera = staticmethod(lambda payload: (np.zeros(3), np.array([0., 0., 0., 1.]), {}))
    build_env_objects = staticmethod(lambda payload: [])
    build_env_config = staticmethod(lambda *args, **kwargs: {})
    build_system_prompt = staticmethod(lambda *args, **kwargs: "Is the object stable?\nUse the native actions.")
    build_force_choice_prompt = staticmethod(lambda *args, **kwargs: "FORCE: choose yes or no.")
    parse_model_output = staticmethod(lambda parsed, **kwargs: dict(parsed))
    score = staticmethod(lambda payload, final_answer, **kwargs: {"correct": final_answer["answer"] == "yes"})


class Client:
    def __init__(self, stop=False):
        self.calls = []
        self.stop = stop

    def generate_json(self, **kwargs):
        self.calls.append({key: deepcopy(value) for key, value in kwargs.items() if key != "attempt_observer"})
        is_final = any(isinstance(item, str) and item.startswith("FORCE:") for item in kwargs["contents"])
        result = {"action": "stop" if self.stop or is_final else "move_forward",
                  "answer": "yes" if is_final else "not sure", "confidence": .9 if is_final else .1,
                  "reasoning": "visible evidence" if is_final else "inspect"}
        return result, json.dumps(result), "stop"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = load_pipeline()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def episode(self, selector=None, max_steps=3, stop=False, module=None, **config_changes):
        p = module or self.pipeline
        source = self.root / "q.json"
        source.write_text("{}")
        reference = self.root / "reference.png"
        reference.write_bytes(b"reference")
        payload = {"_question": "Is the object stable?", "_hf_options": ["yes", "no"],
                   "scene": "scene", "room": "room", "id": "q"}
        client, executed = Client(stop), []
        def capture(task, env, payload, camera_info, pos, quat, path, task_state):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"frame")
            return path
        def execute(task, env, payload, camera_info, pos, quat, action, **kwargs):
            executed.append(action)
            return pos, quat, {"handled": True, "operation": "camera", "action": action}
        config = p.ActiveExploreConfig(
            task="inclined_plane", metadata=source, question_index=0, json_root=None,
            results_root=self.root / "answers", step_image_root=self.root / "steps",
            provider="gpt", model="qwen3.8-27b", api_key="unit-test", max_steps=max_steps, min_steps=1,
            threshold=.8, max_new_tokens=40960, temperature=.2, top_p=.9, robot="R1", overwrite=True,
            enable_thinking=True, reasoning_effort="xhigh")
        for key, value in config_changes.items():
            setattr(config, key, value)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {}, clear=True))
            if selector:
                os.environ["ESI_SELECTOR"] = selector.name
                stack.enter_context(patch.object(runtime.selectors, "get_selector", return_value=selector))
            stack.enter_context(patch.object(runtime, "ReaderClient", return_value=Mock()))
            stack.enter_context(patch.object(runtime, "SimHandle", return_value=Mock()))
            stack.enter_context(patch.object(p, "select_question", return_value=p.SelectedQuestion(payload, source, "q")))
            stack.enter_context(patch.object(p, "load_task_module_for_payload", return_value=Task))
            stack.enter_context(patch.object(p, "build_model_client", return_value=client))
            stack.enter_context(patch.object(p, "task_reference_image_paths", return_value=[reference]))
            stack.enter_context(patch.object(p, "task_capture_image", side_effect=capture))
            stack.enter_context(patch.object(p, "execute_action", side_effect=execute))
            stack.enter_context(patch.object(p, "og", SimpleNamespace(
                Environment=lambda **kw: SimpleNamespace(scene=SimpleNamespace(objects=[]), robots=[]),
                sim=SimpleNamespace(), shutdown=lambda: None)))
            post_query = stack.enter_context(patch.object(p, "task_post_action_query", return_value={}))
            stack.enter_context(patch.object(p.time, "sleep"))
            stack.enter_context(redirect_stdout(io.StringIO()))
            result = p.run_one(config)
        return result, client.calls, executed, post_query

    def test_unset_selector_runs_benchmark_loop(self):
        result, calls, executed, _ = self.episode()
        # Three rounds, then the forced final choice at the step cap.
        self.assertEqual(len(calls), 4)
        self.assertIn("FORCE: choose yes or no.", calls[-1]["contents"])
        self.assertEqual(result["final_answer"]["stopped_by"], "max_steps_forced_choice")
        self.assertEqual(executed, ["move_forward"] * 2)
        # Thinking enables the common controls, so the record carries the per-call model records.
        self.assertEqual([call["call_id"] for call in result["model_calls"]], [1, 2, 3, 4])
        self.assertTrue(all("model_calls" in row for row in result["history"]))
        self.assertEqual(result["predicted_answer"], "yes")
        self.assertNotIn("selector", result)
        self.assertTrue(all("selector" not in row for row in result["history"]))

    def test_action_override_happens_after_base_stop_and_records_both(self):
        selector = SimpleNamespace(name="random", replaces_stop=False, reset=Mock(),
                                   select=Mock(return_value=Decision("turn_left", cost={"scoring_calls": 0}, notes={"test": 1})))
        result, calls, executed, _ = self.episode(selector)
        self.assertEqual(executed, ["turn_left", "turn_left"])
        self.assertEqual(len(calls), 4)
        self.assertEqual(selector.select.call_count, 2)
        record = result["history"][0]["selector"]
        self.assertEqual(record["proposed"]["action"], "move_forward")
        self.assertEqual(record["selected"], "turn_left")
        self.assertEqual(record["notes"], {"test": 1})
        self.assertEqual(result["history"][2]["selector"]["notes"]["reason"], "base_stop")
        selector.select.reset_mock()
        _, _, executed, _ = self.episode(selector, stop=True)
        selector.select.assert_not_called()
        self.assertEqual(executed, [])

    def test_stop_ignored_for_selector_that_preserves_base_stopping(self):
        selector = SimpleNamespace(name="random", replaces_stop=False, reset=Mock(),
                                   select=Mock(return_value=Decision("turn_left", stop=True)))
        result, _, executed, _ = self.episode(selector)
        self.assertEqual(len(executed), 2)
        self.assertFalse(result["history"][0]["selector"]["stop"])

    def test_replacement_stop_skips_round_and_task_followup_calls_then_uses_xhigh(self):
        selector = SimpleNamespace(name="entropy_lookahead", replaces_stop=True, reset=Mock(),
                                   select=Mock(side_effect=[Decision("put_on_slope"), Decision(None, stop=True)]))
        result, calls, executed, post_query = self.episode(selector)
        self.assertEqual(executed, ["put_on_slope"])
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["enable_thinking"])
        self.assertEqual(calls[0]["reasoning_effort"], "xhigh")
        self.assertEqual(calls[0]["max_output_tokens"], 40960)
        self.assertIn("FORCE: choose yes or no.", calls[0]["contents"])
        self.assertIsNone(selector.select.call_args[0][0].proposed)
        self.assertEqual(result["final_answer"]["stopped_by"], "selector_stop_forced_choice")
        post_query.assert_not_called()

    def test_round_30_forces_final_answer_even_if_selector_never_stops(self):
        selector = SimpleNamespace(name="entropy_lookahead", replaces_stop=True, reset=Mock(),
                                   select=Mock(return_value=Decision("turn_left")))
        result, calls, executed, _ = self.episode(selector, max_steps=31)
        self.assertEqual(len(executed), 29)
        self.assertEqual(selector.select.call_count, 29)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["final_answer"]["steps"], 30)
        self.assertEqual(result["final_answer"]["stopped_by"], "max_steps_forced_choice")

    def test_invalid_selection_is_rejected_before_execution(self):
        for action in ("not a native action", None):
            selector = SimpleNamespace(name="random", replaces_stop=False, reset=Mock(),
                                       select=Mock(return_value=Decision(action)))
            with self.assertRaises(ValueError):
                self.episode(selector)

    def test_replacing_stop_requires_frozen_xhigh_and_base_loop(self):
        selector = SimpleNamespace(name="entropy_lookahead", replaces_stop=True)
        for changes in ({"enable_thinking": False, "reasoning_effort": None},
                        {"reasoning_effort": "medium"}, {"max_new_tokens": 4096},
                        {"native_goal_feedback": True}):
            with self.assertRaises(ValueError):
                self.episode(selector, **changes)

    def test_primitive_pose_matches_native_math_and_full_yaw_restores_orientation(self):
        pos, quat = np.array([1., 2., .1]), np.array([0., 0., 0., 1.])
        from esi_selectors.sim import SimHandle
        handle = SimHandle(self.pipeline, Task, None, {}, {}, {})
        for action in self.pipeline.CAMERA_ACTIONS:
            actual = handle.primitive_pose(pos, quat, action)
            expected = self.pipeline.apply_camera_action(pos, quat, action)
            np.testing.assert_allclose(actual[0], expected[0])
            np.testing.assert_allclose(actual[1], expected[1])
        original = quat.copy()
        for _ in range(24):
            pos, quat = handle.primitive_pose(pos, quat, "turn_right")
        self.assertAlmostEqual(abs(float(np.dot(quat, original))), 1)
        self.assertEqual(handle.primitive_pose(pos, quat, "move_down")[0][2], .01)

    def test_public_physical_domains(self):
        from native_goal_feedback import CAMERA_ACTIONS
        task = SimpleNamespace(TASK_NAME="material_transparency")
        actions = runtime.native_actions(task, "pickup\npour", None)
        self.assertEqual(actions, list(CAMERA_ACTIONS) + ["pickup", "pour"])
        task.TASK_NAME = "stacking_stability"
        actions = runtime.native_actions(task, "pick up <object> | place <object> on top of <object> | "
                                         "place <object> on the floor\nUse only object names from this list: "
                                         "['cup', 'box', 'plate']", None)
        self.assertIn("pick up cup", actions)
        self.assertIn("place cup on top of box", actions)
        self.assertIn("place cup on the floor", actions)
        self.assertNotIn("stop", actions)

    def test_public_options_expand_stacking_orders_and_navigation_slots(self):
        _, options = runtime.question_options({"_question": "Stack?", "_hf_options": ["cup", "box", "plate"]},
                                              "stacking_stability", {})
        self.assertEqual(len(options), 6)
        _, options = runtime.question_options({"_question": "Path?", "_hf_options": [["left", "right"], ["up", "down"]]},
                                              "long_term_navigation", {})
        self.assertEqual(options, ["left | up", "left | down", "right | up", "right | down"])


if __name__ == "__main__":
    unittest.main()
