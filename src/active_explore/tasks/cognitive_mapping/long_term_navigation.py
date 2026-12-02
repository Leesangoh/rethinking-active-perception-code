from .common import *  # noqa: F401,F403
from . import common

TASK_NAME = "long_term_navigation"
TASK_LABEL = "Long-Term Navigation"
TASK_FOCUS = "Plan or evaluate multi-step navigation across the full scene."

LONG_TERM_NAVIGATION_RULES = [
    "Submit choices only for the route steps that contain blanks, in ascending route-step order.",
    "Do not repeat a choice already filled into the route description.",
]


def blank_route_step_ids(payload):
    question_data = common.get_task_context(payload, TASK_LABEL, TASK_FOCUS)["question_data"]
    steps = question_data.get("steps")
    if not isinstance(steps, list):
        raise ValueError("Long-Term Navigation question_data.steps must be a list")
    blank_steps = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        is_blank = bool(common.normalize_text(step.get("placeholder"))) or (
            "answer" in step and bool(step.get("options") or step.get("choices"))
        )
        if not is_blank:
            continue
        step_id = step.get("step_id")
        if not isinstance(step_id, int) or isinstance(step_id, bool) or step_id < 1:
            raise ValueError(f"Long-Term Navigation blank has invalid step_id: {step_id!r}")
        blank_steps.append(step_id)
    normalized_options = common.normalize_options(question_data.get("options"))
    if not (
        isinstance(normalized_options, list)
        and normalized_options
        and all(isinstance(item, list) for item in normalized_options)
    ):
        raise ValueError("Long-Term Navigation options must be a nonempty list of per-blank option lists")
    common._validated_option_step_ids(normalized_options, blank_steps)
    return blank_steps


def build_system_prompt(payload, threshold, min_steps, camera_info=None):
    return common.build_system_prompt_for_task(
        payload,
        threshold,
        min_steps,
        camera_info,
        TASK_LABEL,
        TASK_FOCUS,
        option_step_ids=blank_route_step_ids(payload),
        task_rules=LONG_TERM_NAVIGATION_RULES,
    )


def build_force_choice_prompt(payload, camera_info=None):
    return common.build_force_choice_prompt_for_task(
        payload,
        camera_info,
        TASK_LABEL,
        TASK_FOCUS,
        option_step_ids=blank_route_step_ids(payload),
        task_rules=LONG_TERM_NAVIGATION_RULES,
    )


def score(payload, final_answer, camera_info=None):
    return common.score_for_task(payload, final_answer, camera_info, TASK_LABEL, TASK_FOCUS)
