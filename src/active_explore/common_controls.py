"""Common controls of the benchmark loop and the harness (--common-controls).

Validated task start pose, answer domain from the question's public options,
image-window description and constrained submission schema.
"""
from copy import deepcopy
from itertools import permutations, product
import json
import math
import re

from native_goal_feedback import ContractError

WINDOW_SPEC = """IMAGE INPUT WINDOW (ordinary decision calls)
The current view and available observations from the previous five rounds are
eligible for image input. Views from earlier rounds are not resent as images;
their existing action/reasoning text records remain in the history.
Task-provided reference images are separate from this rolling window. An
ordinary call has a 28-image limit, including references, current view, and
physical-action extra views. References and current view take priority; oldest
eligible history images are removed first when this limit is exceeded.
Only images actually attached to this call are available for visual comparison.
Earlier visual details are available only insofar as your previous text recorded
them; a text record is not a replay of the earlier image.
A task-owned post-action temporal review can supply its own ordered frame panel
instead of the ordinary rolling window; its attached frames are the input.
"""


def validated_pose(position, quaternion):
    """Validate without normalizing or silently replacing native geometry."""
    position = position.tolist() if hasattr(position, "tolist") else position
    quaternion = quaternion.tolist() if hasattr(quaternion, "tolist") else quaternion
    if not isinstance(position, (list, tuple)) or len(position) != 3 or not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4:
        raise ContractError("native camera pose shape is invalid")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in list(position)+list(quaternion)):
        raise ContractError("native camera pose is non-finite")
    if abs(sum(x*x for x in quaternion)-1) > .01:
        raise ContractError("native camera quaternion is not unit length")
    return {"position": list(position), "quaternion_xyzw": list(quaternion)}


def selected_initial_pose(position, quaternion, camera_info):
    """The task module's own start pose, validated, and a copy of its camera info."""
    return validated_pose(position, quaternion), deepcopy(camera_info)


def restore_initial_pose(task, start, camera_info, postprocess_override=None):
    """Start pose after the task's postprocess step, and a copy of the camera info.

    geometric_configuration keeps its task-module start and ignores a camera
    override; other tasks take the postprocess override when one is given.
    """
    info = deepcopy(camera_info)
    if task == "geometric_configuration" or postprocess_override is None:
        return deepcopy(start), info
    if not isinstance(postprocess_override, dict):
        raise ContractError("postprocess camera override is invalid")
    pose = validated_pose(postprocess_override.get("position"), postprocess_override.get("quaternion_xyzw"))
    info["postprocess_camera_override"] = deepcopy(postprocess_override)
    return pose, info


def answer_domain(record, task, *, camera_info=None):
    """Permitted answer strings, built from the question's public options.

    In an option dictionary the keys (A, B, ...) are labels and the values are
    the answers. spatial_relations lists the literal strings A/B as its options,
    so those are its answers.
    """
    source = record.get("options_json", record.get("_hf_options", record.get("options")))
    options = json.loads(source) if isinstance(source, str) else deepcopy(source)
    if isinstance(options, dict):
        if options and all(isinstance(v, list) for v in options.values()):
            raise ContractError("unsupported multi-slot answer options")
        values = list(options.values())
    elif isinstance(options, list) and options and all(isinstance(v, dict) for v in options):
        if not all(isinstance(v.get("text"), str) for v in options):
            raise ContractError("public option objects must contain text")
        values = [v["text"] for v in options]
    elif isinstance(options, list) and options and all(isinstance(v, list) for v in options):
        if task != "long_term_navigation":
            raise ContractError("unsupported nested answer options")
        # One value per combination of slot choices, joined with " | " as the
        # task scorer expects; a single blank keeps its choices as they are.
        values = options[0] if len(options) == 1 else [" | ".join(map(str, p)) for p in product(*options)]
    elif isinstance(options, list):
        if task in ("stacking_stability", "stacking_&_stability"):
            if len(options) != 3 or not all(isinstance(v, str) for v in options):
                raise ContractError("stacking requires three public objects")
            values = [" ".join(f"{i}) {v}" for i, v in enumerate(p, 1)) for p in permutations(options)]
        else:
            # Includes rigid_containment, whose answer is one container name.
            values = options
    else:
        raise ContractError("missing or unsupported answer options")
    if not values or len(values) > 256 or not all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in values):
        raise ContractError("invalid or oversized public answer domain")
    values = list(dict.fromkeys(str(v) for v in values))
    if any(not v.strip() or re.fullmatch(r"(?i)not[ _-]?sure|unsure|unknown|uncertain", v.strip()) for v in values):
        raise ContractError("public domain contains an uncertainty pseudo-option")
    return {"type": "string", "enum": values}


def constrained_submission(schema, domain, *, final_only=False, followup=False, action_domain=None):
    """Submission schema: an anyOf of a continuing and a stopping branch.

    Both branches have the same fields and differ only in the action and answer
    domains, so a stop is available in every call. validate_submission repeats
    the check locally.
    """
    value = deepcopy(schema)
    value["properties"]["answer"] = deepcopy(domain)
    if final_only:
        return value
    if not followup:
        actions = action_domain.get("enum") if isinstance(action_domain, dict) else None
        if (not isinstance(actions,list) or not actions or action_domain != {"type": "string", "enum": actions} or
                len(actions) > 256 or any(not isinstance(a, str) or not a.strip() or a == "stop" for a in actions) or
                len(set(actions)) != len(actions)):
            raise ContractError("an ordinary decision requires a finite action enum")
    stopped, continued = deepcopy(value), deepcopy(value)
    stopped["properties"]["action"] = {"type": "string", "enum": ["stop"]}
    continued["properties"]["action"] = {"type": "null"} if followup else deepcopy(action_domain)
    continued["properties"]["answer"] = {"type": "null"}
    return {"anyOf": [continued, stopped]}


def validate_submission(raw, domain):
    # Local check of a submission against the answer domain.
    if not isinstance(raw, dict):
        raise ContractError("submission must be a JSON object")
    if raw.get("action") == "stop":
        if not isinstance(raw.get("answer"), str) or raw["answer"] not in domain["enum"]:
            raise ContractError("stop answer is outside the public option domain")
    elif raw.get("answer", object()) is not None:
        raise ContractError("continued observation requires answer=null")


def submission_spec(domain):
    return ("\nFINAL SUBMISSION DOMAIN (overrides native unsure/letter placeholders):\n"
            + json.dumps(domain["enum"], ensure_ascii=False)
            + "\nFor action=stop, answer must be exactly one permitted value above, "
              "not an option label or an uncertainty phrase. Literal labels are allowed only "
              "when they themselves are listed answer values. For any continuing action, "
              "answer must be null. Uncertainty in reasoning/goals while continuing is allowed.\n")
