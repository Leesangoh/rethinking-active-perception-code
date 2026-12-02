"""Opt-in bridge between the benchmark-setup loop and the selector interfaces."""
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import sys


def load_selectors():
    # subprocess/httpx often load stdlib selectors before pipeline is imported.
    # A private package name avoids replacing that already-live module.
    name = "esi_selectors"
    if name not in sys.modules:
        path = Path(__file__).parent / "selectors" / "__init__.py"
        spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


selectors = load_selectors()
from esi_selectors.base import Decision, RoundContext
from esi_selectors.reader import ReaderClient
from esi_selectors.sim import SimHandle


def validate_config(selector, config):
    if config.native_goal_feedback:
        raise ValueError("ESI_SELECTOR requires the benchmark-setup loop (without --native-goal-feedback)")
    if selector.replaces_stop and (
            config.provider != "gpt" or config.model != "qwen3.8-27b"
            or not config.enable_thinking or config.reasoning_effort != "xhigh"
            or config.max_new_tokens != 40960):
        raise ValueError("a selector replacing stopping requires the frozen Qwen xhigh final reader (40960 tokens)")


def native_actions(task_module, prompt, env):
    from native_action_domain import public_action_domain

    # Some task schemas already provide a complete concrete command enum.
    schema = getattr(task_module, "ACTION_RESPONSE_SCHEMA", {}) or {}
    enum = schema.get("properties", {}).get("action", {}).get("enum")
    if enum:
        return list(dict.fromkeys(action for action in enum if action != "stop"))
    domain, _ = public_action_domain(task_module.TASK_NAME, prompt)
    return domain["enum"]


def question_options(payload, task_name, camera_info):
    from common_controls import answer_domain

    qa = payload.get("qa") or {}
    question_data = payload.get("question_data") or {}
    question = str(payload.get("_question") or payload.get("question")
                   or qa.get("question") or question_data.get("question") or "")
    source = payload
    if not (payload.get("_hf_options") or payload.get("options")) and question_data.get("options"):
        source = {**payload, "_hf_options": question_data["options"]}
    options = answer_domain(source, task_name, camera_info=camera_info)["enum"]
    return question, options


def reset(selector, pipeline, task_module, payload, camera_info, question_json, work_dir):
    scene, room = task_module.scene_room(payload)
    key = "|".join((task_module.TASK_NAME, scene, room, str(task_module.question_id(payload, question_json))))
    # Deterministic per-question seed derived from the question identity.
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    selector.reset({"payload": payload, "task_name": task_module.TASK_NAME,
                    "camera_info": camera_info, "work_dir": work_dir,
                    "seed": seed, "turn_step": pipeline.TURN_STEP})


def choose(selector, *, task_module, env, payload, camera_info, image_path,
           references, history, proposed, sim, reader, work_dir, step, max_steps, prompt):
    if selector.replaces_stop and step >= min(max_steps, 30):
        decision = Decision(None, stop=True, cost={"candidate_renders": 0, "scoring_calls": 0, "seconds": 0.0},
                            notes={"reason": "max_steps"})
    else:
        question, options = question_options(payload, task_module.TASK_NAME, camera_info)
        actions = native_actions(task_module, prompt, env)
        sim.step = step
        ctx = RoundContext(step, min(max_steps, 30), task_module.TASK_NAME, payload, question, options,
                           image_path, references, history, actions, deepcopy(proposed), sim, reader, work_dir)
        decision = selector.select(ctx)
        if decision.action is None:
            if not (selector.replaces_stop and decision.stop):
                raise ValueError("selector returned no executable action without an honoured stop")
        elif decision.action not in actions:
            raise ValueError(f"selector action is outside the native menu: {decision.action!r}")
    record = {"name": selector.name, "proposed": deepcopy(proposed), "selected": decision.action,
              "stop": bool(selector.replaces_stop and decision.stop),
              "cost": deepcopy(decision.cost), "notes": deepcopy(decision.notes)}
    return decision, record
