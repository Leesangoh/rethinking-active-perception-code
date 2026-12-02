"""Schemas, loop state and submission rules of the observation-goal / outcome-review harness.

Enabled with --native-goal-feedback. Goals and predictions are the model's
stated intentions, not evidence.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GOAL_KEYS = ("uncertainty", "desired_observation", "target_or_region", "completion")
REVIEW_KEYS = ("observed_change", "prediction_check", "consequence_for_next_action")
CHECKS = ("supported", "contradicted", "unclear", "not_applicable")
PUBLIC_RESULT_KEYS = (
    "handled", "operation", "action", "success", "error", "reason", "object",
    "target", "container", "physical_state", "attempts", "current_stack",
)
CAMERA_ACTIONS = (
    "move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
    "turn_left", "turn_right", "turn_up", "turn_down",
)
PROMPT_PATH = Path(__file__).parent / "prompts" / "native_goal_feedback.txt"


class ContractError(ValueError):
    pass


def public_result(result: Any) -> dict:
    return deepcopy({k: result[k] for k in PUBLIC_RESULT_KEYS if k in result}) if isinstance(result, dict) else {}


def load_prompt(move_step: float, turn_step: float, physical_semantics: str) -> str:
    # Text is parameterized from the loop's move and turn step sizes.
    text = PROMPT_PATH.read_text(encoding="utf-8")
    for token, value in {
        "@MOVE@": f"{move_step:g}", "@TURN@": f"{turn_step:g}",
        "@FULL_YAW@": f"{360 / turn_step:g}", "@QUARTER_YAW@": f"{90 / turn_step:g}",
        "@ONE_METRE@": f"{1 / move_step:g}",
    }.items():
        text = text.replace(token, value)
    text = text.replace("@PHYSICAL_ACTION_SEMANTICS@", physical_semantics)
    if "@" in text:
        raise ContractError("unresolved native goal prompt token")
    return text


def validate_config(config) -> None:
    if not config.native_goal_feedback:
        return
    # The harness runs only under the common controls (--common-controls), either
    # with thinking off (4096 tokens) or with xhigh thinking (40960 tokens).
    expected = dict(provider="gpt", model="qwen3.8-27b", max_steps=30,
                    max_new_tokens=4096, temperature=.2, top_p=.9,
                    enable_thinking=False, reasoning_effort=None,
                    retry_empty_length_once=True, common_controls=True)
    if getattr(config, "common_controls_xhigh", False):
        expected.update(enable_thinking=True, reasoning_effort="xhigh", max_new_tokens=40960)
    for key, value in expected.items():
        if getattr(config, key) != value:
            raise ContractError(f"the Goals/review harness requires {key}={value!r}")


def final_round_prompt(round_number: int, maximum: int) -> str:
    return (f"\n[FINAL DECISION ROUND: {round_number} OF {maximum}]\n"
            "No further environment actions are available. Use the current observation and the evidence "
            "already acquired to submit your final answer now. Return action=\"stop\", answer in the "
            "task's required format, and reasoning. If uncertainty remains, choose the best-supported "
            "permitted answer and explain the uncertainty in reasoning. Do not request another action.")


def nullable_schema(schema: dict) -> dict:
    """Add null without introducing a competing oneOf/anyOf output branch."""
    result = deepcopy(schema)
    kind = result.get("type")
    if isinstance(kind, str):
        result["type"] = [kind, "null"] if kind != "null" else "null"
    elif isinstance(kind, list) and "null" not in kind:
        result["type"] = [*kind, "null"]
    if "enum" in result and None not in result["enum"]:
        result["enum"].append(None)
    if "const" in result:
        value = result.pop("const")
        result["enum"] = [value] if value is None else [value, None]
    return result


def response_schema(native: dict | None, *, final_only=False, followup=False, submission_domain=None, action_domain=None) -> dict:
    props = deepcopy((native or {}).get("properties", {}))
    # Some native tasks expose choice_letter/text instead of answer. They are
    # accepted as the submitted answer by the native parser, never mid-episode.
    answer = props.get("answer", {"type": "string"})
    review = {"type": "object", "properties": {k: {"type": "string"} for k in REVIEW_KEYS},
              "required": list(REVIEW_KEYS), "additionalProperties": False}
    review["properties"]["prediction_check"]["enum"] = list(CHECKS)
    goal = {"type": "object", "properties": {k: {"type": "string"} for k in GOAL_KEYS},
            "required": list(GOAL_KEYS), "additionalProperties": False}
    update = {"type": "object", "properties": {
        "operation": {"type": "string", "enum": ["keep", "replace", "clear"]},
        "reason": {"type": "string"}, "new_goal": nullable_schema(goal)},
        "required": ["operation", "reason", "new_goal"], "additionalProperties": False}
    final = {"type": "object", "properties": {"action": {"type": "string", "enum": ["stop"]},
             "answer": answer, "reasoning": {"type": "string"}},
             "required": ["action", "answer", "reasoning"], "additionalProperties": False}
    if final_only:
        if submission_domain is not None:
            from common_controls import constrained_submission
            return constrained_submission(final, submission_domain, final_only=True)
        return final
    cont_props = {k: v for k, v in props.items() if k not in (
        "answer", "confidence", "choice_letter", "choice_text")}
    # One shape for both early submission and continued observation. Native
    # physical commands can be object-bound strings, so do not substitute a
    # camera-only enum. "stop" is allowed; no additional environment verb.
    cont_props.update({"action": {"type": "string"}, "answer": nullable_schema(answer),
                       "reasoning": {"type": "string"}, "outcome_review": review,
                       "goal_update": update, "expected_visible_change": {"type": "string"}})
    continuing = {"type": "object", "properties": cont_props,
                  "required": list(cont_props), "additionalProperties": False}
    if followup:
        # null is a review-only control marker, never an environment action.
        continuing = {"type": "object", "properties": {
            "action": {"type": ["string", "null"], "enum": [None, "stop"]},
            "answer": nullable_schema(answer), "reasoning": {"type": "string"}, "outcome_review": review},
            "required": ["action", "answer", "reasoning", "outcome_review"], "additionalProperties": False}
    if submission_domain is not None:
        from common_controls import constrained_submission
        return constrained_submission(continuing, submission_domain, followup=followup, action_domain=action_domain)
    return continuing


def require_unsubmitted_answer(raw: dict) -> None:
    """Local cross-field rule; a flat decoder schema alone cannot express it.

    Do not execute a continued action while silently accepting a provisional
    answer. No repair call or implicit stop is synthesized on a violation.
    """
    if "answer" not in raw or raw["answer"] is not None:
        raise ContractError("continuing response requires answer=null; action not dispatched")


def explicit_submission(raw: dict, native_parse) -> dict:
    if raw.get("action") != "stop" or "answer" not in raw:
        raise ContractError("only explicit stop with answer can submit")
    if raw["answer"] is None or isinstance(raw["answer"], bool) or not str(raw["answer"]).strip():
        raise ContractError("stop requires a nonempty task-typed answer")
    if not isinstance(raw.get("reasoning"), str):
        raise ContractError("stop requires reasoning")
    # Do not stringify a numeric/structured answer or synthesize a replacement.
    parsed = native_parse(deepcopy(raw))
    if "answer" not in parsed or parsed["answer"] is None:
        raise ContractError("native parser did not return a submitted answer")
    return {"answer": deepcopy(parsed["answer"]), "reasoning": raw["reasoning"]}


@dataclass
class LoopState:
    active_goal: dict | None = None
    goal_version: int = 0
    previous_transition: dict | None = None
    last_errors: list[str] = field(default_factory=list)

    def public(self, step: int, maximum: int) -> dict:
        return deepcopy(dict(decision_round=step, max_decision_rounds=maximum,
                             active_goal=self.active_goal, goal_version=self.goal_version,
                             previous_transition=self.previous_transition,
                             previous_contract_errors=self.last_errors))

    def attach_frame(self, frame: Path, supplied: list[Path]) -> None:
        if self.previous_transition is None:
            return
        t = self.previous_transition
        t["after_frame_id"] = frame.name
        paths = {str(p.resolve()) for p in supplied}
        t["before_image_supplied"] = str((frame.parent / t["before_frame_id"]).resolve()) in paths
        t["after_image_supplied"] = str(frame.resolve()) in paths

    def review_and_update(self, raw: dict) -> dict:
        errors = []
        review = raw.get("outcome_review")
        valid_review = (isinstance(review, dict) and set(review) == set(REVIEW_KEYS)
                        and all(isinstance(review[k], str) for k in REVIEW_KEYS)
                        and review["prediction_check"] in CHECKS)
        review_record = {"model_review": deepcopy(review), "valid": valid_review}
        if not valid_review:
            errors.append("invalid outcome_review")
        elif self.previous_transition is None:
            if review["prediction_check"] != "not_applicable":
                errors.append("no previous execution: prediction_check must be not_applicable")
        else:
            t = self.previous_transition
            if (not t.get("expected_visible_change") or not t.get("before_image_supplied")
                    or not t.get("after_image_supplied")) and review["prediction_check"] != "unclear":
                errors.append("missing comparison evidence: prediction_check must be unclear")
        # Capture review and the OLD goal before applying this decision's update.
        review_record["transition"] = deepcopy(self.previous_transition)
        update = raw.get("goal_update")
        valid_update = isinstance(update, dict) and set(update) == {"operation", "reason", "new_goal"}
        if valid_update:
            op, new = update["operation"], update["new_goal"]
            valid_update = isinstance(update["reason"], str) and (
                op in ("keep", "clear") and new is None or
                op == "replace" and isinstance(new, dict) and set(new) == set(GOAL_KEYS)
                and all(isinstance(new[k], str) and new[k].strip() for k in GOAL_KEYS))
        if not valid_update:
            errors.append("invalid goal_update: previous valid goal retained")
        elif update["operation"] == "replace":
            self.active_goal = deepcopy(update["new_goal"])
            self.goal_version += 1
        elif update["operation"] == "clear":
            self.active_goal = None
            self.goal_version += 1
        prediction = raw.get("expected_visible_change")
        if not isinstance(prediction, str):
            errors.append("missing/invalid expected_visible_change")
            prediction = None
        self.last_errors = errors
        return {"review": review_record, "goal_update_valid": valid_update,
                "errors": deepcopy(errors), "expected_visible_change": prediction}

    def proposal(self, step, action, source, frame, aux) -> dict:
        return deepcopy({"decision_round": step, "action": action, "action_source": source,
            "execution_status": "proposed", "goal_version_for_action": self.goal_version,
            "goal_for_action": self.active_goal, "goal_update_valid": aux["goal_update_valid"],
            "expected_visible_change": aux["expected_visible_change"], "before_frame_id": frame.name,
            "after_frame_id": None, "before_image_supplied": True, "after_image_supplied": False,
            "public_action_result": {}})

    def executed(self, proposal: dict, result: dict) -> None:
        self.previous_transition = deepcopy(proposal)
        self.previous_transition.update(execution_status="executed", public_action_result=public_result(result))
