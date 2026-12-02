"""Prompt section that describes a task's physical commands.

The text is built from the action menu that ``public_action_domain`` extracts
from the task prompt (physical actions and object names).
"""
from __future__ import annotations

import json

from native_goal_feedback import ContractError


def _header(menu: dict) -> list[str]:
    actions = menu["physical_actions"]
    bindings = menu["public_bindings"]
    lines = [
        "PHYSICAL ACTION SEMANTICS (task-aware for this question)",
        "Physical commands change task objects or run a physical test; they are not camera commands.",
        "Use only an exact command in PERMITTED EXACT PHYSICAL COMMANDS below.",
        "Any object/container/reference text in a command is bound only to a public name printed",
        "in the preserved native task prompt. The finite decoder domain does not reveal hidden names.",
    ]
    if bindings:
        lines.append("PUBLIC COMMAND BINDINGS: " + json.dumps(bindings, ensure_ascii=False))
    lines.append("PERMITTED EXACT PHYSICAL COMMANDS: " + json.dumps(actions, ensure_ascii=False))
    lines.extend([
        "The next ordinary CURRENT VIEW is captured after the action. Any task-produced extra frames",
        "are labeled as extra views in later prompts. Read action-result success/error fields: requesting",
        "a command is not proof that its intended physical effect succeeded.",
    ])
    return lines


def _stacking() -> list[str]:
    return [
        "pick up <public object>: moves that object to a fixed robot-hand grasp. Only one grasp",
        "  constraint is active; another pickup detaches the previous one and no reset is promised.",
        "  A successful pickup may add a robot-eye frame. Unknown/missing objects report failure.",
        "place <public object> on top of <public object>: the native task rule requires picking up",
        "  the first object beforehand. The executor does not hard-reject an unheld object, so obey",
        "  that stated precondition. It samples a placement, settles physics for 60 steps, and accepts",
        "  only an on-top, upright result. Success releases the grasp and updates current_stack.",
        "  Failure restores the attempted object's pre-action pose and, if it was held, tries to",
        "  reattach it. A self-placement spelling is present in the stateless enum but cannot form",
        "  a valid object-on-itself test; do not select it.",
        "place <public object> on the floor: reset/undo path. It releases and restores that object",
        "  to its dataset initial pose, preserves the other objects' current poses, settles physics,",
        "  and clears both held-object and current-stack state. Missing object/pose reports failure.",
    ]


def _rigid() -> list[str]:
    return [
        "pick up <public object>: grasps the one public object with a fixed robot-hand constraint.",
        "  Only one grasp constraint exists. Success may add a robot-eye frame. A name that does not",
        "  match the public object, a missing object, or a missing robot reports failure.",
        "put <public object> inside <public container>: intended use is after pickup. The executor does",
        "  not hard-reject an unheld object, so obey that precondition. It releases the object and tries",
        "  up to 30 sampled placements, steps physics, and reports success only when the containment test",
        "  passes. It may add a robot-eye result frame. On failure it restores the pre-action object pose",
        "  and, if the object was held, attempts to restore the grasp. There is no separate public undo",
        "  command; a successful placement remains in the selected container.",
    ]


def _inclined() -> list[str]:
    return [
        "put_on_slope: takes no object argument. It places the task object at the slope midpoint and",
        "  runs 30 physics simulation steps from the current camera view, saving every frame. The",
        "  ordinary history exposes every second frame as extra views, and the task-owned immediate",
        "  follow-up receives the full ordered 30-frame sequence to judge sliding or falling.",
        "  A missing slope or task object reports failure without a substitute action. A successful",
        "  rollout leaves the object after the simulated motion; there is no public reset/undo command.",
    ]


def _material() -> list[str]:
    return [
        "pickup: takes no argument. The executor moves the container upward by at least 0.30 m; if the",
        "  small object is geometrically inside before pickup, it is moved by the same displacement.",
        "  It automatically uses an executor-computed action camera and returns labeled before/after",
        "  extra frames. Missing objects report failure. This is a deterministic relocation test, not",
        "  a persistent robot-held state, and it has no public undo command.",
        "pour: takes no argument and has no pickup precondition in the executor. It moves the small",
        "  object above and horizontally beyond the container rim, then reports whether it cleared the",
        "  rim. It uses the same executor-computed action camera and returns before/after extra frames.",
        "  Missing objects report failure. The moved object is not reset and there is no public undo.",
    ]


_DETAILS = {
    "stacking_stability": _stacking,
    "rigid_containment": _rigid,
    "inclined_plane": _inclined,
    "material_transparency": _material,
}


def physical_action_semantics(task_name: str, native_prompt: str, menu: dict) -> str:
    """Return the physical-action section of the harness prompt."""
    if menu.get("task") != task_name:
        raise ContractError("physical semantics/action-domain task mismatch")
    actions = menu.get("physical_actions")
    bindings = menu.get("public_bindings")
    if not isinstance(actions, list) or not isinstance(bindings, list):
        raise ContractError("physical semantics requires the action menu")
    if task_name in _DETAILS:
        if not actions:
            raise ContractError("physical task has no finite public actions")
        lines = [*_header(menu), *_DETAILS[task_name]()]
    elif actions:
        raise ContractError("camera-only task unexpectedly has physical actions")
    else:
        lines = [
            "PHYSICAL ACTION SEMANTICS (task-aware for this question)",
            "This task exposes no physical command in its finite public action domain. Use one of the",
            "ten permitted camera commands or stop.",
        ]
    if (any(a not in menu["domain"]["enum"] for a in actions)
            or any(name not in native_prompt for name in bindings)):
        raise ContractError("physical semantics names an action outside the enum or a name absent from the task prompt")
    return "\n".join(lines)
