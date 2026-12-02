"""stdlib + jsonschema CPU contracts; no Docker, simulator or API access."""
import argparse
import ast
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace, ModuleType
import unittest

import jsonschema
import common_controls as cc
import native_goal_feedback as ng
import native_model_config as nmc
from native_goal_runtime import run_episode

HERE = Path(__file__).resolve().parents[1]


def real_definitions():
    tree = ast.parse((HERE / "pipeline.py").read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name in ("ActiveExploreConfig", "parse_args", "collect_contents")]
    m = ModuleType("common_controls_cpu_pipeline")
    m.__dict__.update(dict(argparse=argparse, dataclass=dataclass, Path=Path, json=json))
    sys.modules[m.__name__] = m
    exec(compile(ast.Module(body=ast.parse("from __future__ import annotations").body + nodes,
                           type_ignores=[]), str(HERE / "pipeline.py"), "exec"), m.__dict__)
    return m


def config():
    return real_definitions().parse_args(["--task", "linear_alignment", "--metadata", "question.json",
        "--provider", "gpt", "--model", "qwen3.8-27b", "--native-goal-feedback", "--common-controls",
        "--retry-empty-length-once"])


def xhigh_config():
    return real_definitions().parse_args(["--task", "linear_alignment", "--metadata", "question.json",
        "--provider", "gpt", "--model", "qwen3.8-27b", "--native-goal-feedback", "--common-controls",
        "--common-controls-xhigh", "--enable-thinking", "--reasoning-effort", "xhigh",
        "--retry-empty-length-once", "--max-new-tokens", "40960", "--temperature", "0.2",
        "--top-p", "0.9"])


def decision(action="move_up", answer=None):
    return {"action": action, "answer": answer, "reasoning": "not sure yet",
            "outcome_review": dict(zip(ng.REVIEW_KEYS, ["observed", "not_applicable", "choose"])),
            "goal_update": {"operation": "keep", "new_goal": None, "reason": "same goal"},
            "expected_visible_change": "a changed observation"}


class Pose(list):
    """A list with the numpy methods the loop calls on camera poses."""
    def copy(self): return Pose(self)
    def tolist(self): return list(self)


def record():
    return {"options_json": '["yes", "no"]', "answer": "must not be read",
            "gt_camera_poses": [{"camera_pose": {"position": p, "quaternion_xyzw": [0, 0, 0, 1]}}
                                for p in ([1, 2, 3], [4, 5, 6])]}


class CommonControls(unittest.TestCase):
    def test_cli_common_modes(self):
        for goal in (False, True):
            c = config(); c.native_goal_feedback = goal
            nmc.validate(c); ng.validate_config(c)
            self.assertTrue(c.common_controls)
            self.assertEqual(nmc.settings(c), dict(enable_thinking=False, reasoning_effort=None, retry_empty_length=True))

    def test_thinking_without_xhigh_condition_rejected(self):
        for key, value in (("enable_thinking", True), ("reasoning_effort", "medium"), ("max_new_tokens", 40960)):
            c = config(); setattr(c, key, value)
            with self.assertRaises(ValueError): nmc.validate(c)

    def test_thinking_xhigh_is_explicit_and_wire_complete(self):
        c = xhigh_config(); nmc.validate(c); ng.validate_config(c)
        self.assertTrue(c.common_controls and c.common_controls_xhigh)
        self.assertEqual(nmc.settings(c), dict(enable_thinking=True, reasoning_effort="xhigh",
            retry_empty_length=True))
        for key, expected in dict(max_new_tokens=40960, temperature=.2, top_p=.9).items():
            self.assertEqual(getattr(c, key), expected)

    def test_thinking_xhigh_flag_cannot_be_used_without_common_controls(self):
        c = xhigh_config(); c.common_controls = False
        with self.assertRaisesRegex(ValueError, "requires --common-controls"): nmc.validate(c)

    def test_start_is_the_task_module_pose(self):
        pose, info = cc.selected_initial_pose(Pose([7, 8, 9]), Pose([0, 0, 0, 1]), {})
        self.assertEqual(pose, {"position": [7, 8, 9], "quaternion_xyzw": [0, 0, 0, 1]})
        self.assertEqual(info, {})
        for task in ("linear_alignment", "stacking_stability", "geometric_configuration"):
            restored, _ = cc.restore_initial_pose(task, pose, info)
            self.assertEqual(restored, pose)

    def test_geometry_start_matches_the_question_overview_view(self):
        """geometric_configuration starts at the question's own overview render entry (camera_poses "_key": "4.png")."""
        src = (HERE / "tasks/spatial_relations/geometric_configuration.py").read_text()
        self.assertIn('OVERVIEW_VIEW_KEY = "4.png"', src)
        self.assertIn("overview_render_view", src)
        self.assertNotIn("gt_camera_poses", src)

    def test_camera_info_is_copied_unchanged(self):
        native = {"qa": {"rel_A_correct": "left"}, "view": {"position": [7, 8, 9], "keep": True}}
        before = deepcopy(native)
        _, info = cc.selected_initial_pose([7, 8, 9], [0, 0, 0, 1], native)
        self.assertEqual(info, before)
        info["view"]["position"].append(0)
        self.assertEqual(native, before)

    def test_postprocess_override_replaces_start(self):
        start, info = cc.selected_initial_pose([1, 2, 3], [0, 0, 0, 1], {"qa": "same"})
        before = deepcopy(info)
        override = {"position": [99, 99, 99], "quaternion_xyzw": [0, 0, 0, -1]}
        pose, after = cc.restore_initial_pose("stacking_stability", start, info, override)
        self.assertEqual(pose, override); self.assertEqual(after["qa"], "same")
        self.assertEqual(after["postprocess_camera_override"], override)
        self.assertEqual(info, before)

    def test_geometry_ignores_postprocess_override(self):
        start, info = cc.selected_initial_pose([1, 2, 3], [0, 0, 0, 1], {})
        override = {"position": [9, 9, 9], "quaternion_xyzw": [0, 0, 0, 1]}
        pose, after = cc.restore_initial_pose("geometric_configuration", start, info, override)
        self.assertEqual(pose, start)
        self.assertNotIn("postprocess_camera_override", after)

    def test_invalid_override_raises(self):
        start, info = cc.selected_initial_pose([1, 2, 3], [0, 0, 0, 1], {})
        for bad in ({}, {"position": [1, 2, 3]}, {"position": [float("nan"), 2, 3], "quaternion_xyzw": [0, 0, 0, 1]}, [1]):
            with self.subTest(bad=bad), self.assertRaises(ng.ContractError):
                cc.restore_initial_pose("stacking_stability", start, info, bad)

    def test_bad_pose_fails_closed(self):
        bad = [(None, [0, 0, 0, 1]), ([1, 2], [0, 0, 0, 1]), ([1, 2, 3], [0, 0, 0, 0])]
        for value in (float("nan"), float("inf"), True, "1"):
            bad.append(([value, 2, 3], [0, 0, 0, 1]))
        for pos, quat in bad:
            with self.subTest(pos=pos, quat=quat), self.assertRaises(ng.ContractError):
                cc.selected_initial_pose(pos, quat, {})

    def test_label_dictionary_values_only(self):
        domain = cc.answer_domain({"options_json": '{"A":0,"B":1,"C":2}'}, "linear_alignment")
        self.assertEqual(domain["enum"], ["0", "1", "2"])

    def test_option_objects_use_text_not_labels(self):
        self.assertEqual(cc.answer_domain({"options": [{"option_id": "A", "text": "apple"},
            {"option_id": "B", "text": "ball"}]}, "linear_alignment")["enum"], ["apple", "ball"])

    def test_actual_literal_options_not_invented_aliases(self):
        self.assertEqual(cc.answer_domain({"options": ["A", "B"]}, "spatial_relations")["enum"], ["A", "B"])

    def test_multi_slot_dictionary_rejected(self):
        with self.assertRaises(ng.ContractError):
            cc.answer_domain({"options": {"A": ["left", "right"], "C": ["above", "below"]}}, "linear_alignment")

    def test_stacking_all_permutations_not_gt_orders(self):
        values = cc.answer_domain({"options": ["box", "jar", "can"], "answer": [["box", "jar", "can"]]}, "stacking_stability")["enum"]
        self.assertEqual(len(values), 6)
        self.assertIn("1) can 2) jar 3) box", values)

    def test_native_containment_domain_is_container_names(self):
        self.assertEqual(cc.answer_domain({"options": ["cup", "basket"], "answer_type": "sequence"},
            "rigid_containment")["enum"], ["cup", "basket"])

    def test_navigation_sequence_uses_native_delimiter(self):
        self.assertEqual(cc.answer_domain({"options": [["room1", "room2"], ["room3"]]},
            "long_term_navigation")["enum"], ["room1 | room3", "room2 | room3"])

    def test_answer_key_and_gt_mutations_cannot_affect_domain(self):
        r = record(); before = cc.answer_domain(r, "linear_alignment")
        r["answer"] = ["poisoned", None]; r["metadata_json"] = "NOT JSON"; r["gt_camera_poses"] = None
        self.assertEqual(cc.answer_domain(r, "linear_alignment"), before)

    def test_ambiguous_domain_rejected(self):
        for options in (None, [], ["yes", "not sure"], [True, False], {"A": []}, [{"option_id": "A"}]):
            with self.subTest(options=options), self.assertRaises(ng.ContractError):
                cc.answer_domain({"options": options}, "linear_alignment")

    def test_wire_schema_all_three_kinds(self):
        domain = cc.answer_domain(record(), "linear_alignment")
        for final, follow in ((False, False), (True, False), (False, True)):
            schema = ng.response_schema(None, final_only=final, followup=follow, submission_domain=domain,
                                        action_domain={'type':'string','enum':list(ng.CAMERA_ACTIONS)})
            jsonschema.Draft7Validator.check_schema(schema)
            text = json.dumps(schema)
            self.assertNotIn('"oneOf"', text)
            self.assertNotIn('"if"', text)
            if final:
                self.assertNotIn('"anyOf"', text)
            else:
                self.assertEqual(len(schema['anyOf']), 2)
                left, right = deepcopy(schema['anyOf'])
                self.assertEqual(left['required'], right['required'])
                for branch in (left, right):
                    branch['properties'].pop('action')
                    branch['properties'].pop('answer')
                self.assertEqual(left, right)
            value = decision("stop", "yes")
            if final: value = {k:value[k] for k in ("action", "answer", "reasoning")}
            if follow: value = {k:value[k] for k in ("action", "answer", "reasoning", "outcome_review")}
            jsonschema.validate(value, schema)
            for answer in (None, "not sure", "not_sure", "unsure", "A", "C", "", "Yes"):
                with self.subTest(final=final, follow=follow, answer=answer), self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate({**value, "answer": answer}, schema)
            if not final:
                value.update(action=None if follow else "move_up", answer=None)
                jsonschema.validate(value, schema)
                with self.assertRaises(jsonschema.ValidationError): jsonschema.validate({**value, "answer": "yes"}, schema)

    def test_local_defense_never_synthesizes_answer(self):
        domain = cc.answer_domain(record(), "linear_alignment")
        for r in (decision("stop", None), decision("stop", "not sure"), decision("move_up", "yes")):
            before = deepcopy(r)
            with self.assertRaises(ng.ContractError): cc.validate_submission(r, domain)
            self.assertEqual(r, before)
        cc.validate_submission(decision(), domain)

    def test_real_collector_window_and_28_cap(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); history = []
            for i in range(1, 8):
                frame = p / f"step_{i:03d}.png"; frame.touch()
                history.append(dict(step=i, image=frame.name, reasoning=f"record-{i}", action="move_up"))
            current=p/"current.png"; current.touch()
            collect=real_definitions().collect_contents
            values=collect(current,history,"prompt",native_goal_feedback=True)
            images=[x for x in values if isinstance(x,Path)]
            self.assertEqual(images, [p/h["image"] for h in history[-5:]]+[current])
            self.assertIn("record-1", values[0])
            extras=[]
            for i in range(40):
                f=p/f"extra{i}.png"; f.touch(); extras.append(str(f))
            history[-1]["extra_image_paths"]=extras
            values=collect(current,history,"prompt",native_goal_feedback=True)
            self.assertEqual(len([x for x in values if isinstance(x,Path)]),28)
            self.assertIn(current,values)

    def test_prompt_is_window_description_not_extra_strategy(self):
        self.assertIn("previous five rounds",cc.WINDOW_SPEC)
        self.assertIn("28-image limit",cc.WINDOW_SPEC)
        self.assertIn("oldest",cc.WINDOW_SPEC)
        self.assertNotIn("should",cc.WINDOW_SPEC)

    def test_runtime_round30_no_extra_calls_thinking_off(self):
        self.run_fake([decision() for _ in range(29)]+[dict(action="stop",answer="yes",reasoning="final")], expected_actions=29)

    def test_runtime_early_stop(self):
        for step in (1, 2, 7, 29):
            with self.subTest(step=step):
                self.run_fake([decision() for _ in range(step-1)]+[decision("stop","no")],
                              expected_actions=step-1)

    def test_missing_native_action_enum_fails_closed(self):
        for domain in (None, {'type':'string'}, {'type':'string','enum':['stop']},
                       {'type':'string','enum':['move_up','move_up']}):
            with self.assertRaises(ng.ContractError):
                ng.response_schema(None, submission_domain={'type':'string','enum':['yes']},action_domain=domain)

    def test_physical_command_not_replaced_with_camera_only_enum(self):
        actions=['put_on_slope','pick_up_obj_near_test object','place box on top of bottle']
        schema = ng.response_schema(None, submission_domain=cc.answer_domain(record(), 'linear_alignment'),
                                    action_domain={'type':'string','enum':list(ng.CAMERA_ACTIONS)+actions})
        self.assertNotIn('"pattern"',json.dumps(schema))
        for action in actions:
            jsonschema.validate(decision(action), schema)
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(decision(action, 'yes'), schema)

    def test_runtime_physical_followup_stop(self):
        self.run_fake([decision("put_on_slope"), {k:v for k,v in decision("stop","yes").items()
                     if k in ("action","answer","reasoning","outcome_review")}],expected_actions=1,physical=True)

    def run_fake(self, replies, expected_actions, physical=False):
        task=SimpleNamespace(TASK_NAME="inclined_plane" if physical else "linear_alignment",ACTION_RESPONSE_SCHEMA=None)
        requests=[]; actions=[]; remaining=iter(replies)
        def generate(**kwargs):
            requests.append(kwargs); r=next(remaining); jsonschema.validate(r,kwargs["response_schema"])
            return r,json.dumps(r),"stop"
        def capture(*args):
            f=args[6]; f.parent.mkdir(parents=True,exist_ok=True); f.write_bytes(b"testframe"); return f
        def execute(*args,**kwargs):
            actions.append(args[6]); return args[4].copy(),args[5].copy(),{"handled":True}
        def post(task,calls,payload,camera_info,frame,history,result,*args,**kwargs):
            return calls.post_action_decision([frame],"ordered native frames") if physical else {}
        pipe=SimpleNamespace(MOVE_STEP=.25,TURN_STEP=15,collect_contents=real_definitions().collect_contents,
             task_build_system_prompt=lambda *a:"TASK: yes or no"+(' put_on_slope' if physical else ''),task_parse_model_output=lambda task,raw,*a:deepcopy(raw),
             task_capture_image=capture,execute_action=execute,task_post_action_query=post)
        with tempfile.TemporaryDirectory() as d:
            final,history,_,_,meta=run_episode(pipe,task,None,{"_hf_options":["yes","no"]},{},Pose([0,0,1]),Pose([0,0,0,1]),{},
                SimpleNamespace(generate_json=generate),config(),Path(d),[])
            self.assertEqual(len(actions),expected_actions)
            self.assertEqual(len(requests),len(replies))
            self.assertTrue(all(r["enable_thinking"] is False and r["reasoning_effort"] is None for r in requests))
            self.assertEqual(final["answer"],replies[-1]["answer"])
            self.assertTrue(all("answer" not in h for h in history if h.get("execution_status")=="executed"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
