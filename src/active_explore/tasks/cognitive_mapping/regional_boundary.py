from .common import *  # noqa: F401,F403
from . import common

TASK_NAME = "regional_boundary"
TASK_LABEL = "Regional Boundary"
TASK_FOCUS = "Identify room or region boundaries from layout and passage evidence."

REGIONAL_BOUNDARY_RULES = [
    "In this task, a region means a named semantic room assignment, not merely one visually continuous open floor area.",
    "For a same-region question, directly locate both queried objects before answering.",
    "Failure to find a queried object is not evidence that the objects are in different regions.",
    "For a wall-mounted or boundary-adjacent object, infer its region from its mounting side and nearby room-identity cues.",
    "Record each located object, its nearby room cues, and any crossed boundary in the textual evidence so it remains available after an old image leaves the recent-view window.",
    "Distinguish a real room boundary from furniture, a decorative divider, or an open-plan transition.",
]


def build_system_prompt(payload, threshold, min_steps, camera_info=None):
    return common.build_system_prompt_for_task(
        payload,
        threshold,
        min_steps,
        camera_info,
        TASK_LABEL,
        TASK_FOCUS,
        task_rules=REGIONAL_BOUNDARY_RULES,
    )


def build_force_choice_prompt(payload, camera_info=None):
    return common.build_force_choice_prompt_for_task(
        payload,
        camera_info,
        TASK_LABEL,
        TASK_FOCUS,
        task_rules=REGIONAL_BOUNDARY_RULES,
    )


def score(payload, final_answer, camera_info=None):
    return common.score_for_task(payload, final_answer, camera_info, TASK_LABEL, TASK_FOCUS)
