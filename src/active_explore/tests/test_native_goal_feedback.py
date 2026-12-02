"""CPU contracts: no simulator initialization, no endpoint requests.

Pipeline definitions are compiled from their REAL source with injected simulator
dependencies. Task builders/parsers execute normally; OG imports are inert mocks.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from dataclasses import dataclass
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import sys
import time
import types
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import native_goal_feedback as ng
import native_model_config as nmc
from native_goal_prompt import MIRROR_GUIDANCE, REFLECTION_CHECK_PROCEDURE, transform_native_prompt
from native_goal_runtime import run_episode

HERE = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(os.environ.get("ESI_DATASET_ROOT", HERE.parents[1] / "dataset" / "json_clean"))
needs_dataset = pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="ESI-Bench dataset/json_clean not found")


def pipeline_definitions():
    tree = ast.parse((HERE / "pipeline.py").read_text())
    # Preserve actual function bodies, CLI, constants, and dataclass definitions.
    # No module-level OmniGibson imports or simulator startup is evaluated.
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) or
             isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets)]
    future = ast.parse("from __future__ import annotations").body
    module = types.ModuleType("native_pipeline_cpu")
    module.__dict__.update(globals())
    module.__name__ = "native_pipeline_cpu"
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=future+nodes, type_ignores=[]), str(HERE / "pipeline.py"), "exec"), module.__dict__)
    return module


@pytest.fixture
def p():
    return pipeline_definitions()


@pytest.mark.parametrize("task_name", ["spatial_relations", "correspondence"])
def test_mirror_guidance_is_preserved_for_other_mirror_tasks(task_name):
    before = "Original task evidence rule."
    after = transform_native_prompt(before, task_name=task_name)
    assert after == before + "\n\n" + MIRROR_GUIDANCE
    assert "do not assume a fixed left-right mapping" in after
    assert "explicit exception" in after


def test_reflection_authoring_uses_check_procedure_instead_of_mirror_guidance():
    before = "Original task evidence rule."
    after = transform_native_prompt(before, task_name="reflection_authoring")
    assert after == before + "\n\n" + REFLECTION_CHECK_PROCEDURE
    assert "MIRROR OBSERVATION GUIDANCE" not in after
    assert "move_backward at least 2 times" in after
    assert "move_right at least 4 times" in after
    assert "MUST NOT stop before completing the procedure" in after


def test_non_mirror_prompt_is_byte_unchanged_by_guidance_path():
    before = "Original task evidence rule."
    assert transform_native_prompt(before, task_name="linear_alignment") == before


@pytest.fixture
def cfg(p, tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("ESI_"):
            monkeypatch.delenv(key)
    return p.parse_args(["--task", "linear_alignment", "--metadata", str(tmp_path / "q.json"),
        "--provider", "gpt", "--model", "qwen3.8-27b", "--native-goal-feedback",
        "--common-controls", "--retry-empty-length-once"])


def response(action="move_up", operation="replace", check="not_applicable"):
    return {"action": action, "answer": None, "reasoning": "Need a discriminating observation.",
            "outcome_review": dict(zip(ng.REVIEW_KEYS, ["Observed change", check, "Next choice"])),
            "goal_update": {"operation": operation, "reason": "new evidence",
                            "new_goal": dict.fromkeys(ng.GOAL_KEYS, "public observation") if operation == "replace" else None},
            "expected_visible_change": "The target might become visible."}


def submission(answer="yes", **kwargs):
    return {**response("stop", operation="keep", **kwargs), "answer": answer,
            "expected_visible_change": ""}


def assert_no_union(schema):
    if isinstance(schema, dict):
        assert not {"oneOf", "anyOf"}.intersection(schema)
        for value in schema.values(): assert_no_union(value)
    elif isinstance(schema, list):
        for value in schema: assert_no_union(value)


def test_state_immutable_review_before_goal_update(tmp_path):
    state = ng.LoopState()
    raw = response()
    aux = state.review_and_update(raw)
    proposal = state.proposal(1, "move_up", "model", tmp_path / "step_001.png", aux)
    state.executed(proposal, {"handled": True, "secret_pose": [1, 2, 3]})
    before = deepcopy(state.previous_transition)
    raw["goal_update"]["new_goal"]["completion"] = "modified response"
    next_raw = response(check="unclear")
    next_raw["goal_update"]["new_goal"]["completion"] = "new goal"
    record = state.review_and_update(next_raw)
    assert record["review"]["transition"] == before == state.previous_transition
    assert state.active_goal["completion"] == "new goal"
    assert state.goal_version == 2
    assert "secret_pose" not in json.dumps(state.public(2, 30))


@pytest.mark.parametrize("bad", [None, [], {}, {"operation": "replace", "reason": "x", "new_goal": None},
                                  {"operation": "keep", "reason": "x", "new_goal": {}}])
def test_bad_aux_keeps_goal_without_changing_action(bad):
    state = ng.LoopState()
    state.review_and_update(response())
    old = deepcopy(state.active_goal)
    raw = response(); raw["goal_update"] = bad
    record = state.review_and_update(raw)
    assert not record["goal_update_valid"] and state.active_goal == old
    assert raw["action"] == "move_up" and state.goal_version == 1


def test_image_supply_flags(p, tmp_path):
    image = tmp_path / "step_002.png"; image.write_bytes(b"frame")
    old = tmp_path / "step_001.png"; old.write_bytes(b"previous")
    h = [{"step": 1, "action": "move_up", "image": old.name, "reasoning": "reason", "execution_status": "executed"}]
    contents = p.collect_contents(image, h, "prompt", native_goal_feedback=True)
    text = "\n".join(str(x) for x in contents)
    assert "answer=" not in text and "conf=" not in text
    state = ng.LoopState(previous_transition={"before_frame_id": old.name})
    state.attach_frame(image, [x for x in contents if isinstance(x, Path)])
    assert state.previous_transition["before_image_supplied"]
    state.attach_frame(image, [image])
    assert not state.previous_transition["before_image_supplied"]


def test_schema_not_mutated_single_shape_nullable_answer():
    from jsonschema import validate
    native = {"properties": {"action": {"type": "string"}, "answer": {"type": "integer"}, "confidence": {"type": "number"}}}
    old = deepcopy(native)
    schema = ng.response_schema(native)
    assert native == old
    assert_no_union(schema)
    assert set(("outcome_review", "goal_update", "expected_visible_change", "answer")) <= set(schema["required"])
    assert schema["properties"]["answer"]["type"] == ["integer", "null"]
    assert "confidence" not in schema["properties"]
    validate(response(), schema)
    validate(submission(2), schema)
    final = ng.response_schema(native, final_only=True)
    assert final["properties"]["answer"]["type"] == "integer"
    assert_no_union(final)
    validate({"action": "stop", "answer": 2, "reasoning": "observed"}, final)


@pytest.mark.parametrize("answer", [{"type": "integer", "enum": [1, 2]},
    {"type": "string", "const": "yes"}, {"type": "object", "properties": {"x": {"type": "number"}}}])
def test_nullable_preserves_native_domain_and_does_not_mutate(answer):
    from jsonschema import validate
    old = deepcopy(answer)
    nullable = ng.nullable_schema(answer)
    assert answer == old
    assert_no_union(nullable)
    validate(None, nullable)
    validate(1 if answer["type"] == "integer" else "yes" if answer["type"] == "string" else {"x": 1}, nullable)


@pytest.mark.parametrize("bad", [None, "2", True])
def test_final_native_integer_type_remains_strict(bad):
    from jsonschema import validate, ValidationError
    schema = ng.response_schema({"properties": {"answer": {"type": "integer"}}}, final_only=True)
    with pytest.raises(ValidationError):
        validate({"action": "stop", "answer": bad, "reasoning": "test"}, schema)


def test_followup_has_single_shape_stop_or_review():
    from jsonschema import validate, ValidationError
    schema = ng.response_schema(FakeTask.ACTION_RESPONSE_SCHEMA, followup=True)
    assert_no_union(schema)
    review = {"action": None, "answer": None, "reasoning": "still ambiguous",
              "outcome_review": response()["outcome_review"]}
    validate(review, schema)
    validate({**review, "action": "stop", "answer": "yes"}, schema)
    with pytest.raises(ValidationError): validate({**review, "action": "move_up"}, schema)


@pytest.mark.parametrize("key,value", [("enable_thinking", True), ("reasoning_effort", "xhigh"),
        ("retry_empty_length_once", False), ("common_controls", False), ("max_steps", 31), ("max_new_tokens", 40960)])
def test_flag_validation(cfg, key, value):
    setattr(cfg, key, value)
    with pytest.raises(ng.ContractError): ng.validate_config(cfg)


def test_xhigh_condition_validates(cfg):
    cfg.common_controls_xhigh, cfg.enable_thinking, cfg.reasoning_effort, cfg.max_new_tokens = True, True, "xhigh", 40960
    ng.validate_config(cfg); nmc.validate(cfg)
    cfg.max_new_tokens = 4096
    with pytest.raises(ng.ContractError): ng.validate_config(cfg)


def test_baseline_can_use_common_flags_without_goal(cfg):
    cfg.native_goal_feedback = False
    ng.validate_config(cfg); nmc.validate(cfg)
    assert nmc.settings(cfg) == {"enable_thinking": False, "reasoning_effort": None, "retry_empty_length": True}


@needs_dataset
def test_real_geometry_start_is_the_overview_render_view(monkeypatch):
    install_cpu_og_stubs(monkeypatch)
    task = importlib.import_module("tasks.spatial_relations.geometric_configuration")
    paths = sorted((DATASET_ROOT / "Spatial Relations/Geometric Configuration").rglob("*.json"))[:20]
    assert paths
    for path in paths:
        raw = json.loads(path.read_text())
        payload = pipeline_definitions().payload_from_hf_row(raw)
        pos, quat, info = task.initial_camera(payload)
        overview = [v for v in task.pose_records(payload) if v.get("_key") == "4.png"]
        assert info["selection"] == "overview_render_view" and len(overview) == 1
        assert list(pos) == overview[0]["position"] and list(quat) == overview[0]["quaternion_xyzw"]


class FakeTask:
    TASK_NAME = "inclined_plane"
    ACTION_RESPONSE_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}
    @staticmethod
    def build_system_prompt(*args, **kwargs):
        return ('TASK: yes or no.\nPhysical action: put_on_slope\nOutput ONLY valid JSON:\n'
                '{"action":"<action>","answer":"yes|no","confidence":<float>}\n')
    @staticmethod
    def parse_model_output(raw, **kwargs):
        return {"action": raw.get("action", "move_forward"), "answer": raw.get("answer", "not sure"),
                "confidence": raw.get("confidence", 0.), "reasoning": raw.get("reasoning", "")}


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies); self.calls = []
    def generate_json(self, **kwargs):
        self.calls.append(kwargs)
        return (r := next(self.replies)), json.dumps(r), "stop"


def run_fake(p, cfg, tmp_path, replies, physical=False, client=None, dispatched=None):
    client = client or FakeClient(replies)
    dispatched = [] if dispatched is None else dispatched
    def capture(*args):
        frame = args[6]; frame.parent.mkdir(parents=True, exist_ok=True); frame.write_bytes(b"image")
        return frame
    p.task_capture_image = capture
    def execute(*args, **kwargs):
        dispatched.append(args[6]); return args[4]+np.array([0., 0., .25]), args[5], {"handled": True, "operation": "camera"}
    p.execute_action = execute
    if physical:
        def post(task, calls, payload, camera_info, frame, history, result, *args, **kwargs):
            return calls.post_action_decision([frame], "Native temporal question")
        p.task_post_action_query = post
    result = run_episode(p, FakeTask(), None, {"_hf_options": ["yes", "no"]}, {}, np.zeros(3),
                         np.array([0., 0., 0., 1.]), {}, client, cfg, tmp_path / "frames", [])
    return result, dispatched, client


def test_round30_only_stop_29_dispatches_and_no_mid_answer(p, cfg, tmp_path):
    replies = [response(check="not_applicable" if i==0 else "supported") for i in range(29)]
    # Null is not a provisional answer. A spurious confidence cannot stop it.
    replies[0].update(confidence=1.)
    replies.append({"action": "stop", "answer": "yes", "reasoning": "seen"})
    result, actions, client = run_fake(p, cfg, tmp_path, replies)
    final, history, _, _, metadata = result
    assert len(actions) == 29 and len(client.calls) == 30
    assert final["stopped_by"] == "budget_stop"
    assert all("answer" not in h and "confidence" not in h for h in history[:-1])
    assert "FINAL DECISION ROUND: 30 OF 30" in client.calls[-1]["contents"][-1]
    assert metadata["calls"]["final_round"] == 1
    assert all(c["enable_thinking"] is False and c["reasoning_effort"] is None for c in client.calls)


def test_stop_round1_never_dispatches(p, cfg, tmp_path):
    result, actions, client = run_fake(p, cfg, tmp_path, [submission()])
    assert not actions and len(client.calls) == 1 and result[0]["steps"] == 1
    assert result[1][0]["auxiliary"]["review"]["valid"]


def test_early_stop_preserves_last_executed_transition_review(p, cfg, tmp_path):
    result, actions, client = run_fake(p, cfg, tmp_path, [response(), submission(check="supported")])
    assert len(actions) == 1 and len(client.calls) == 2
    review = result[1][-1]["auxiliary"]["review"]
    assert review["transition"]["action"] == "move_up"
    assert review["transition"]["expected_visible_change"] == response()["expected_visible_change"]
    assert result[4]["state"]["goal_version"] == 1


@pytest.mark.parametrize("answer", ["yes", 2])
def test_nonstop_nonnull_answer_never_dispatches_or_synthesizes_stop(p, cfg, tmp_path, answer):
    replies = [{**response(), "answer": answer}]
    client, dispatched = FakeClient(replies), []
    with pytest.raises(ng.ContractError, match="answer=null"):
        run_fake(p, cfg, tmp_path, replies, client=client, dispatched=dispatched)
    assert not dispatched and len(client.calls) == 1


def test_stop_null_answer_cannot_submit(p, cfg, tmp_path):
    with pytest.raises(ng.ContractError, match="outside the public option domain"):
        run_fake(p, cfg, tmp_path, [submission(None)])


@pytest.mark.parametrize("answer", ["not sure", "maybe"])
def test_off_domain_submission_fails_without_synthesis_or_retry(p, cfg, tmp_path, answer):
    # An answer outside the public options is neither repaired, re-asked nor
    # replaced by a forced-choice call; the episode raises.
    replies = [submission(answer)]
    client, dispatched = FakeClient(replies), []
    with pytest.raises(ng.ContractError, match="outside the public option domain"):
        run_fake(p, cfg, tmp_path, replies, client=client, dispatched=dispatched)
    assert not dispatched and len(client.calls) == 1


def test_bad_final_cancels_no_extra_call(p, cfg, tmp_path):
    replies = [response() for _ in range(30)]
    client, dispatched = FakeClient(replies), []
    with pytest.raises(ng.ContractError, match="final round"):
        run_fake(p, cfg, tmp_path, replies, client=client, dispatched=dispatched)
    assert len(dispatched) == 29 and len(client.calls) == 30


def test_aux_invalid_does_not_repair_or_change_action(p, cfg, tmp_path):
    first = {"action": "turn_left", "answer": None, "reasoning": "see the side"}
    result, actions, client = run_fake(p, cfg, tmp_path, [first, submission("no")])
    assert actions == ["turn_left"] and len(client.calls) == 2
    assert result[1][0]["auxiliary"]["errors"]


def test_post_action_explicit_stop_and_temporal_frame(p, cfg, tmp_path):
    result, actions, client = run_fake(p, cfg, tmp_path,
        [response("put_on_slope"), {"action": "stop", "answer": "yes", "reasoning": "motion evidence",
                                  "outcome_review": response()["outcome_review"]}], True)
    assert actions == ["put_on_slope"] and len(client.calls) == 2
    assert result[0]["stopped_by"] == "post_action_explicit_stop"
    assert result[4]["calls"]["task_followup"] == 1
    assert any(isinstance(x, Path) for x in client.calls[-1]["contents"])


def test_post_action_review_then_next_native_decision(p, cfg, tmp_path):
    review = {"action": None, "answer": None, "reasoning": "ambiguous",
              "outcome_review": response()["outcome_review"]}
    result, actions, client = run_fake(p, cfg, tmp_path,
        [response("put_on_slope"), review, submission("no")], True)
    assert len(client.calls) == 3 and len(actions) == 1
    assert "answer" not in result[1][0]


def test_missing_action_not_native_default(p, cfg, tmp_path):
    with pytest.raises(ng.ContractError, match="outside native public enum"):
        run_fake(p, cfg, tmp_path, [{"answer": None}])


def test_strict_retry_identical_and_usage(monkeypatch):
    from models.gpt import GPTModel
    replies = [types.SimpleNamespace(choices=[types.SimpleNamespace(
        message=types.SimpleNamespace(content=c, reasoning="thinking"), finish_reason=f)],
        usage=types.SimpleNamespace(model_dump=lambda: {"completion_tokens": 200, "completion_tokens_details": {"reasoning_tokens": 120}}))
        for c, f in [("", "length"), ('{"action":"stop","answer":"yes"}', "stop")]]
    requests, records = [], []
    def create(**kwargs):
        requests.append(deepcopy(kwargs)); return replies.pop(0)
    model = GPTModel.__new__(GPTModel); model.model = "qwen3.8-27b"
    mock = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    model.client = types.SimpleNamespace(with_options=lambda **kwargs: mock)
    parsed, _, _ = model.generate_json(contents=["prompt"], system_instruction="JSON", enable_thinking=True,
        reasoning_effort="medium", retry_empty_length=True, attempt_observer=records.append)
    assert len(requests) == 2 and requests[0] == requests[1] and parsed["answer"] == "yes"
    assert requests[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "medium"}
    assert nmc.normalize_usage(records[-1]["usage"])["reasoning_tokens"] == 120
    assert nmc.normalize_usage(None)["reasoning_tokens"] is None


@pytest.mark.parametrize("mode", ["empty", "length", "malformed", "api_error"])
def test_generation_failures_never_disable_thinking(mode):
    from models.gpt import GPTModel
    calls = []
    def create(**kwargs):
        calls.append(deepcopy(kwargs))
        if mode == "api_error": raise ConnectionError("test")
        content = "" if mode == "empty" else "not-json" if mode == "malformed" else '{"action":"stop"}'
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=content), finish_reason="length" if mode == "length" else "stop")], usage=None)
    raw = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    model = GPTModel.__new__(GPTModel); model.model = "qwen3.8-27b"
    model.client = types.SimpleNamespace(with_options=lambda **kwargs: raw)
    with pytest.raises((ValueError, RuntimeError, ConnectionError)):
        model.generate_json(contents=[], system_instruction="test", enable_thinking=True,
                            reasoning_effort="medium", retry_empty_length=True)
    assert len(calls) == (2 if mode in ("empty", "length") else 1)
    assert all(x == calls[0] for x in calls)
    assert all(x["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True for x in calls)


@pytest.mark.parametrize("operation", ["keep", "clear"])
def test_goal_update_version_rules(operation):
    state = ng.LoopState(); state.review_and_update(response())
    old = deepcopy(state.active_goal)
    state.review_and_update(response(operation=operation))
    assert state.goal_version == (1 if operation == "keep" else 2)
    assert state.active_goal == (old if operation == "keep" else None)


def test_usage_includes_retry_cost_without_inventing_missing_tokens(cfg, tmp_path):
    class Provider:
        def generate_json(self, **kwargs):
            observer = kwargs["attempt_observer"]
            for attempt, status, count in [(1, "length", 4096), (2, "completed", 500)]:
                observer({"attempt": attempt, "status": "started"})
                observer({"attempt": attempt, "status": status,
                          "usage": {"completion_tokens": count}, "wall_seconds": 1})
            return {}, "{}", "stop"
    model = nmc.ConfiguredClient(Provider(), cfg, tmp_path)
    model.context(2, "ordinary"); model.generate_json(contents=[])
    records = model.summaries(2)
    assert [r["usage"]["completion_tokens"] for r in records[0]["attempts"]] == [4096, 500]
    assert records[0]["usage"]["reasoning_tokens"] is None


def install_cpu_og_stubs(monkeypatch):
    for name in ("omnigibson", "omnigibson.macros", "omnigibson.objects", "omnigibson.objects.dataset_object", "omnigibson.object_states",
                 "omnigibson.utils", "omnigibson.utils.constants", "omnigibson.utils.object_state_utils",
                 "omnigibson.utils.usd_utils", "omnigibson.utils.transform_utils", "omnigibson.lazy"):
        monkeypatch.setitem(sys.modules, name, MagicMock())


@needs_dataset
def test_all_17_task_prompt_builders_and_parser(p, monkeypatch):
    install_cpu_og_stubs(monkeypatch)
    from tasks._registry import SMALL_TASK_MODULES
    checked = set()
    for path in sorted(DATASET_ROOT.glob("*/*/*/*/*.json")):
        row = json.loads(path.read_text())
        if not p.is_hf_question_row(row): continue
        payload = p.payload_from_hf_row(row)
        from tasks._registry import module_for_payload
        name = module_for_payload(payload)
        if not name or name in checked: continue
        task = importlib.import_module(name)
        _, _, camera = task.initial_camera(payload)
        before = p.task_build_system_prompt(task, payload, .8, 3, camera, {})
        from native_action_domain import public_action_domain
        from common_controls import answer_domain
        domain, menu = public_action_domain(task.TASK_NAME, before)
        from native_physical_semantics import physical_action_semantics
        physical_section = physical_action_semantics(task.TASK_NAME, before, menu)
        assert set(menu["physical_actions"]) <= set(domain["enum"])
        assert all(name in before for name in menu["public_bindings"])
        assert "@PHYSICAL_ACTION_SEMANTICS@" not in ng.load_prompt(.25, 15, physical_section)
        from jsonschema import Draft7Validator
        enum_schema = ng.response_schema(getattr(task, "ACTION_RESPONSE_SCHEMA", None),
            submission_domain=answer_domain(payload,task.TASK_NAME,camera_info=camera), action_domain=domain)
        assert '"pattern"' not in json.dumps(enum_schema)
        for action in domain['enum']:
            candidate=response(action=action)
            Draft7Validator(enum_schema).validate(candidate)
            native=p.task_parse_model_output(task,candidate,payload,{})
            assert native['action']==action.strip().lower(),(task.TASK_NAME,action,native['action'])
        after = transform_native_prompt(before, task_name=task.TASK_NAME)
        assert "confidence" not in after.lower(), name
        assert after and "answer" in after.lower(), name
        from jsonschema import Draft202012Validator
        for schema in [ng.response_schema(getattr(task, "ACTION_RESPONSE_SCHEMA", None), **flags)
                       for flags in ({}, {"final_only": True}, {"followup": True})]:
            Draft202012Validator.check_schema(schema)
            assert_no_union(schema)
        p.task_parse_model_output(task, {"action": "stop", "answer": "not sure", "reasoning": "test"}, payload, {})
        checked.add(name)
    assert len(checked) == 17 == len(SMALL_TASK_MODULES), checked
