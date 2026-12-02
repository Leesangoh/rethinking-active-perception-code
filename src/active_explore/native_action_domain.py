"""Finite action menu of a task, expanded from the command templates and object
names printed in its prompt.

The menu lists every spelling the task's parser accepts; it does not filter by
scene state. The task's parser and executor keep their own preconditions.
"""
import ast
from copy import deepcopy
from itertools import product

from native_goal_feedback import CAMERA_ACTIONS, ContractError

PHYSICAL_TASKS = frozenset(("stacking_stability", "rigid_containment", "inclined_plane", "material_transparency"))


def public_action_domain(task_name, native_prompt):
    """Return the action enum and the menu (physical actions and object names).

    Verb templates and names are used exactly as build_system_prompt prints
    them. All ordered object pairs, including self-pairs, are listed; the enum
    does not encode whether a placement will work or what is currently held.
    """
    from tasks._registry import SMALL_TASK_MODULES
    known = {v.rsplit(".", 1)[-1] for v in SMALL_TASK_MODULES.values()}
    if task_name not in known or not isinstance(native_prompt, str):
        raise ContractError("unsupported task or missing task prompt")
    actions = list(CAMERA_ACTIONS)
    physical, bindings, templates = [], [], []

    def line(prefix):
        matches = [s[len(prefix):].strip() for s in native_prompt.splitlines() if s.startswith(prefix)]
        if len(matches) != 1 or not matches[0]:
            raise ContractError("object binding missing or ambiguous in the task prompt: " + prefix)
        return matches[0]

    def names(values):
        if not isinstance(values,list) or not values or not all(isinstance(v, str) and v.strip() and "\n" not in v for v in values):
            raise ContractError("empty or invalid object binding")
        return list(dict.fromkeys(values))

    if task_name == "stacking_stability":
        bindings = names(ast.literal_eval(line("Use only object names from this list: ")))
        reset = "place <object> on the floor"
        templates = ["pick up <object>", "place <object> on top of <object>", reset]
        physical += ["pick up " + name for name in bindings]
        physical += [f"place {a} on top of {b}" for a, b in product(bindings, repeat=2)]
        physical += [reset.replace("<object>", name) for name in bindings]
    elif task_name == "rigid_containment":
        obj = line("Object to place: "); containers = names(line("Containers: ").split("; "))
        bindings = [obj, *containers]
        templates = ["pick up <object>", "put <object> inside <container>"]
        physical = ["pick up " + obj, *[f"put {obj} inside {c}" for c in containers]]
    elif task_name == "inclined_plane":
        physical = templates = ["put_on_slope"]
    elif task_name == "material_transparency":
        physical = templates = ["pickup", "pour"]
    else:
        # A camera-only task must not print a physical command template.
        if any(t in native_prompt for t in ("pick up <object>", "put <object> inside",
                    "place <object>", "put back <object>", "pick_up_obj_near_", "put_on_slope")):
            raise ContractError("physical command template in a camera-only task prompt")
    for template in templates:
        if template not in native_prompt:
            raise ContractError("physical command missing from the task prompt: " + template)
    actions = list(dict.fromkeys([*actions, *physical]))
    if not actions or len(actions) > 256 or any(not isinstance(a, str) or not a.strip() or
            a == "stop" or "<object>" in a or "<container>" in a for a in actions):
        raise ContractError("invalid or oversized action enum")
    domain = {"type": "string", "enum": actions}
    menu = {"task": task_name, "domain": deepcopy(domain), "physical_actions": physical,
            "public_bindings": bindings}
    return domain, menu
