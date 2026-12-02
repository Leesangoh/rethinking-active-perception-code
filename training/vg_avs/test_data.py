from __future__ import annotations

import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from build_sft import answer_spec, iter_query_states, label_query, read_manifest, target_views
from common import ACTOR_ROOT, CAMERA_ACTIONS, native_modules, require_disjoint, validate_states
from poses import camera_label, pose_distance, primitive_pose, valid_pose
from render_candidates import candidate_jobs, render_state
from rewards import RewardTable
from score_candidates import outcome_score
from train_grpo import generation_batch
from train_sft import action_accuracy
from training_common import language_lora_targets


POSE = {"position": [0., 0., 1.], "quaternion_xyzw": Rotation.from_euler("x", 90, degrees=True).as_quat().tolist()}


def state():
    return {"state_id": "abc", "question_key": "Big/Small/Beechwood_0_int/room/q.json",
            "split": "train", "camera": POSE, "question": "Which?", "options": ["yes", "no"],
            "correct_indices": [0], "actions": [*CAMERA_ACTIONS, "pickup"]}


class PoseTests(unittest.TestCase):
    def test_math_matches_actual_native_implementation(self):
        # Extract pure functions via AST so the regression oracle comes from
        # pipeline.py without importing its simulator or GPU dependencies.
        source = ast.parse((ACTOR_ROOT / "src/active_explore/pipeline.py").read_text())
        nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in ("rotate_vec", "apply_camera_action")]
        scope = {"np": np, "Rotation": Rotation, "MOVE_STEP": 0.25, "TURN_STEP": 15.0}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "native_camera_math", "exec"), scope)
        rng = np.random.RandomState(42)
        for _ in range(8):
            pose = {"position": rng.randn(3).tolist(), "quaternion_xyzw": Rotation.random(random_state=rng).as_quat().tolist()}
            for action in CAMERA_ACTIONS:
                pos, quat = scope["apply_camera_action"](np.array(pose["position"]), np.array(pose["quaternion_xyzw"]), action)
                computed = primitive_pose(pose, action)
                np.testing.assert_allclose(computed["position"], pos, atol=1e-12)
                np.testing.assert_allclose(computed["quaternion_xyzw"], quat, atol=1e-12)

    def test_native_forward_and_clamp(self):
        self.assertAlmostEqual(primitive_pose(POSE, "move_forward")["position"][1], 0.25)
        low = {**POSE, "position": [0., 0., 0.1]}
        self.assertEqual(primitive_pose(low, "move_down")["position"][2], 0.01)

    def test_nearest_target_label_and_pitch(self):
        for action in ("move_forward", "turn_left", "turn_up", "turn_down"):
            target = primitive_pose(POSE, action)
            label = camera_label(POSE, [{"camera_pose": target, "view_id": "gt"}])
            self.assertEqual(label["label"], action)
            self.assertGreater(label["pose_gain"], 0)
        label = camera_label(POSE, [{"camera_pose": POSE}])
        self.assertLessEqual(label["pose_gain"], 0)

    def test_yaw_wrap_and_quaternion_sign(self):
        a = {**POSE, "quaternion_xyzw": Rotation.from_euler("zx", [179, 90], degrees=True).as_quat().tolist()}
        b = {**POSE, "quaternion_xyzw": Rotation.from_euler("zx", [-179, 90], degrees=True).as_quat().tolist()}
        # Use world-z yaw rotation to preserve the horizon.
        a["quaternion_xyzw"] = (Rotation.from_euler("z", 179, degrees=True) * Rotation.from_quat(POSE["quaternion_xyzw"])).as_quat().tolist()
        b["quaternion_xyzw"] = (Rotation.from_euler("z", -179, degrees=True) * Rotation.from_quat(POSE["quaternion_xyzw"])).as_quat().tolist()
        self.assertAlmostEqual(pose_distance(a, b), 0.25 * np.deg2rad(2))
        self.assertAlmostEqual(pose_distance(a, {**a, "quaternion_xyzw": [-q for q in a["quaternion_xyzw"]]}), 0)
        self.assertIsNone(valid_pose({**POSE, "quaternion_xyzw": [0, 0, 0, 0]}))


class DataTests(unittest.TestCase):
    def test_physical_labels_require_correct_dispatched_trajectory(self):
        targets = [{"camera_pose": primitive_pose(POSE, "move_forward")}]
        query = {"camera": POSE, "observed_action": "pickup", "dispatched": True}
        actions = [*CAMERA_ACTIONS, "pickup"]
        self.assertEqual(label_query(query, targets, actions, True)["label"], "pickup")
        self.assertEqual(label_query(query, targets, actions, False)["label"], "move_forward")
        query["dispatched"] = False
        self.assertEqual(label_query(query, targets, actions, True)["label"], "move_forward")

    def test_unhandled_action_is_not_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory)
            (episode / "step_001.png").write_bytes(b"frame")
            answer = {"history": [{"step": 1, "camera": POSE, "action": "pickup", "action_result": {"handled": False}}]}
            query = list(iter_query_states(answer, episode))[0]
            self.assertFalse(query["dispatched"])

    def test_before_action_frame_alignment_and_stop_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory)
            for n in (1, 2, 3):
                (episode / "step_{:03d}.png".format(n)).write_bytes(b"test")
            next_pose = primitive_pose(POSE, "move_forward")
            answer = {"start_pose": POSE, "history": [
                {"step": 1, "image": "step_001.png", "action": "move_forward", "camera": POSE},
                {"step": 2, "image": "step_002.png", "action": "pickup", "camera": next_pose,
                 "action_result": {**next_pose, "handled": True}},
                {"step": 3, "image": "step_003.png", "action": "stop"},
            ]}
            states = list(iter_query_states(answer, episode))
            self.assertEqual(states[0]["camera"], POSE)
            self.assertEqual(states[1]["camera"], next_pose)
            self.assertEqual(states[2]["camera"], next_pose)
            self.assertEqual([r["action"] for r in states[2]["prefix"]], ["move_forward", "pickup"])

    def test_stop_without_camera_uses_start_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory)
            (episode / "step_001.png").write_bytes(b"frame")
            answer = {"start_pose": POSE, "history": [{"step": 1, "action": "stop", "image": "step_001.png"}]}
            states = list(iter_query_states(answer, episode))
            self.assertEqual([(s["step"], s["camera"], s["dispatched"]) for s in states], [(1, POSE, False)])

    def test_targets_use_gt_pose_not_start_pose(self):
        moved = primitive_pose(POSE, "move_forward")
        record = {"camera_poses": [POSE], "gt_camera_poses": [{"view_id": "gt.png", "camera_pose": moved}]}
        self.assertEqual(target_views(record), [{"view_id": "gt.png", "camera_pose": moved}])

    def test_answer_domains_multiple_correct_and_geometry_alias(self):
        _, domain = native_modules()
        record = {"question": "Stack these", "options_json": '["a", "b", "c"]'}
        _, options, indices = answer_spec(record, {"ground_truth": [["a", "b", "c"], ["c", "b", "a"]]}, "stacking_stability", domain)
        self.assertEqual(len(options), 6)
        self.assertEqual(len(indices), 2)
        record = {"question": "Which triangle?", "options_json": '["equilateral","isosceles","random"]'}
        self.assertEqual(answer_spec(record, {"ground_truth": "random triangle"}, "geometric_configuration", domain)[2], [2])

    def test_rigid_uses_tested_object_only(self):
        _, domain = native_modules()
        record = {"question": "Which container for each object?", "options_json": '["box", "basket"]',
                  "metadata_json": '{"containee":{"cat":"gift_box"}}',
                  "answer": '[{"_key":"gift box","value":"box"},{"_key":"ball","value":"basket"}]'}
        question, _, indices = answer_spec(record, {}, "rigid_containment", domain)
        self.assertEqual(indices, [0])
        self.assertIn("gift box", question)
        self.assertNotIn("ball", question)

    def test_manifest_task_spelling_matches_actor(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            path.write_text('{"task": "stacking_&_stability", "metadata": "a"}\n'
                            '{"task": "connectivity", "metadata": "b"}\n')
            rows = list(read_manifest(path))
            self.assertEqual([r["task"] for r in rows], ["stacking_stability", "connectivity"])
            self.assertEqual([r["metadata"] for r in rows], ["a", "b"])

    def test_no_train_val_or_test_leak(self):
        with self.assertRaises(ValueError):
            require_disjoint([state()], [{**state(), "split": "val"}])
        with self.assertRaises(ValueError):
            validate_states([{**state(), "question_key": "Big/Small/Pomaria_0_int/room/q.json"}], "train")


class RewardAndRenderTests(unittest.TestCase):
    def test_reward_state_action_lookup(self):
        table = RewardTable([{"state_id": "abc", "action": "move_forward", "correctness": 1, "ok": True,
                              "scored": True}], [state()])
        completions = ['{"action":"move_forward"}', '{"action":"pickup"}', '{"action":"stop"}',
                       '{"action":"move_left", "answer":"yes"}', 'move_forward']
        self.assertEqual(table.reward(completions, ["abc"] * 5), [1.3, 0.3, 0.0, 0.0, 0.0])
        conversational = [[{"role": "assistant", "content": '{"action":"move_forward"}'}]]
        self.assertEqual(table.reward(conversational, ["abc"]), [1.3])

    def test_conflicting_scores_fail(self):
        row = {"state_id": "abc", "action": "move_forward", "correctness": 1, "ok": True, "scored": True}
        with self.assertRaises(ValueError):
            RewardTable([row, {**row, "correctness": 0}], [state()])

    def test_scoring_uses_outcome_and_sums_valid_answers(self):
        s = {**state(), "options": ["a", "b", "c"], "correct_indices": [0, 2]}
        calls = []
        class Reader:
            def option_distribution(self, images, question, options):
                calls.append((images, question, options))
                return [.2, .3, .5]
        outcome = {"state_id": "abc", "ok": True, "image": "/outcome.png"}
        scored = outcome_score(Reader(), s, outcome)
        self.assertAlmostEqual(scored["correct_probability"], .7)
        self.assertEqual(scored["correctness"], 1)
        self.assertEqual(calls[0][0], [Path("/outcome.png")])
        self.assertFalse(outcome_score(Reader(), s, {**outcome, "ok": False})["scored"])
        self.assertEqual(len(calls), 1)

    def test_preview_contract(self):
        s = state()
        class Sim:
            def camera_pose(self):
                return POSE["position"], POSE["quaternion_xyzw"]
            def preview(self, action, path):
                path.write_bytes(b"preview")
                return SimpleNamespace(action=action, image_path=path, ok=True)
        with tempfile.TemporaryDirectory() as directory:
            jobs = list(candidate_jobs([s]))
            outcomes = list(render_state(Sim(), s, jobs, directory))
            self.assertEqual(len(outcomes), 10)
            self.assertEqual(len({r["job_id"] for r in outcomes}), 10)
            self.assertTrue(all(Path(r["image"]).is_file() for r in outcomes))
            with self.assertRaises(ValueError):
                list(render_state(Sim(), {**s, "camera": primitive_pose(POSE, "move_up")}, jobs, directory))


class TrainingTests(unittest.TestCase):
    def test_three_gpu_group_divisibility(self):
        self.assertEqual(generation_batch(3, 1, 16), 48)
        with self.assertRaises(ValueError):
            generation_batch(3, 1, 8)

    def test_vision_excluded_from_lora(self):
        class Linear:
            pass
        targets = language_lora_targets([
            ("model.visual.layers.0.q_proj", Linear()),
            ("model.language_model.layers.0.q_proj", Linear()),
            ("model.language_model.layers.0.mlp.down_proj", Linear()),
        ], Linear)
        self.assertEqual(len(targets), 2)
        self.assertTrue(all("visual" not in name for name in targets))

    def test_completion_metric_masks_prompt_and_shifts(self):
        prediction = SimpleNamespace(predictions=np.array([[99, 4, 5, 6, 0], [0, 4, 9, 6, 0]]),
                                     label_ids=np.array([[-100, -100, 4, 5, 6], [-100, -100, 4, 5, 6]]))
        self.assertEqual(action_accuracy(prediction)["action_accuracy"], .5)


if __name__ == "__main__":
    unittest.main()
