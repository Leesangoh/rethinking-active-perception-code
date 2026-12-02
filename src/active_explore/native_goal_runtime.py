"""Native episode loop with explicit submission; simulator operations are injected.

Native capture, action dispatch, task post-action query, parser, and scorer stay
owned by pipeline/tasks. The benchmark loop's confidence/answer-history resolver is not used.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from common_controls import WINDOW_SPEC, answer_domain, submission_spec, validate_submission
from native_action_domain import public_action_domain
from native_goal_feedback import (
    ContractError, LoopState, explicit_submission, final_round_prompt,
    load_prompt, public_result, response_schema, require_unsubmitted_answer,
)
from native_goal_prompt import transform_native_prompt
from native_model_config import settings
from native_physical_semantics import physical_action_semantics


def ask_within_contract(calls, kind, contents, schema, check):
    """One model call; a reply that breaks the contract raises."""
    parsed, raw, finish = calls.ask(kind, contents, schema)
    check(parsed)
    return parsed, raw, finish


class EpisodeCalls:
    def __init__(self, client, config):
        self.client, self.config = client, config
        self.counts = {"ordinary": 0, "final_round": 0, "task_followup": 0}

    def ask(self, kind, contents, schema):
        self.counts[kind] += 1
        return self.client.generate_json(
            contents=contents, system_instruction="Return exactly one valid JSON object and nothing else.",
            response_schema=schema, max_output_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature, top_p=self.config.top_p,
            **settings(self.config), fallback=None,
        )


def run_episode(pipeline, task, env, payload, camera_info, pos, quat, task_state,
                model_client, config, step_image_dir, references):
    state, history = LoopState(), []
    calls = EpisodeCalls(model_client, config)
    task_name = getattr(task, "TASK_NAME", None)
    if not task_name:
        raise ContractError("task module is missing TASK_NAME")
    original = pipeline.task_build_system_prompt(task, payload, config.threshold,
                                               config.min_steps, camera_info, task_state)
    task_prompt = transform_native_prompt(original, task_name=task_name)
    submission_domain = answer_domain(payload, task_name, camera_info=camera_info)
    action_domain, menu = public_action_domain(task_name, original)
    physical_semantics = physical_action_semantics(task_name, original, menu)
    contract = (load_prompt(pipeline.MOVE_STEP, pipeline.TURN_STEP, physical_semantics)
                + "\n\n" + WINDOW_SPEC + submission_spec(submission_domain))
    native_schema = getattr(task, "ACTION_RESPONSE_SCHEMA", None)
    parse = lambda raw: pipeline.task_parse_model_output(task, raw, payload, task_state)
    final = None

    def metadata():
        return {"calls": deepcopy(calls.counts),
                "action_dispatches": sum(h.get("execution_status") == "executed" for h in history),
                "state": state.public(len(history), config.max_steps),
                "submission_domain": deepcopy(submission_domain)}

    for step in range(1, config.max_steps + 1):
        frame = pipeline.task_capture_image(task, env, payload, camera_info, pos, quat,
                                            step_image_dir / f"step_{step:03d}.png", task_state)
        # Compute availability AFTER applying exactly the native image-selection rules.
        contents = pipeline.collect_contents(frame, history, "", reference_image_paths=references,
                                              native_goal_feedback=True)
        supplied = [p for p in contents if isinstance(p, Path)]
        if len(supplied) > 28:
            raise ContractError("native mandatory reference/current images exceed 28; refusing silent truncation")
        state.attach_frame(frame, supplied)
        public_state = state.public(step, config.max_steps)
        prompt = task_prompt + "\n\n" + contract + "\n\nOBSERVATION_LOOP_STATE\n" + json.dumps(public_state)
        final_only = step == config.max_steps
        if hasattr(model_client, "context"):
            model_client.context(step, "final_round" if final_only else "ordinary")
        if final_only:
            prompt += final_round_prompt(step, config.max_steps)
        contents[-1] = prompt
        def ordinary_contract(parsed):
            validate_submission(parsed, submission_domain)
            if parsed.get("action") != "stop" and parsed.get("action") not in action_domain["enum"]:
                raise ContractError("action outside native public enum; not dispatched")
        parsed, raw, finish = ask_within_contract(calls, "final_round" if final_only else "ordinary", contents,
                                        response_schema(native_schema, final_only=final_only, submission_domain=submission_domain,
                                                        action_domain=action_domain), ordinary_contract)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("action"), str) or not parsed["action"].strip():
            raise ContractError("missing/invalid action; no implicit movement or repair call")
        requested = parsed["action"].strip().lower()
        # STOP is explicit, not inferred from a task parser's fallback.
        if requested == "stop":
            submitted = explicit_submission({**parsed, "action": "stop"}, parse)
            # The ordinary stop uses the same auxiliary shape as a move.
            # Preserve its review of the last real transition; no new
            # action/prediction becomes an executed transition here.
            stop_aux = state.review_and_update(deepcopy(parsed)) if not final_only else {}
            final = {**submitted, "answer_step": step, "steps": step,
                     "stopped_by": "budget_stop" if final_only else "model_stop"}
            history.append({"step": step, "action": "stop", "image": frame.name,
                            "execution_status": "not_dispatched_stop", "action_source": "model",
                            "reasoning": parsed.get("reasoning", ""), "answer": submitted["answer"],
                            "raw_output": raw, "finish_reason": finish,
                            "auxiliary": stop_aux})
            break
        if final_only:
            raise ContractError("final round requires stop+answer; action cancelled, no round 31")
        require_unsubmitted_answer(parsed)
        # Deep-copy auxiliary fields BEFORE native parsers normalize/drop them.
        aux = state.review_and_update(deepcopy(parsed))
        core = {k: deepcopy(v) for k, v in parsed.items() if k not in (
            "answer", "confidence", "choice_letter", "choice_text",
            "outcome_review", "goal_update", "expected_visible_change")}
        if any(k in parsed for k in ("confidence", "choice_letter", "choice_text")):
            state.last_errors.append("intermediate answer/confidence ignored; only stop submits")
        native = parse(core)
        action = native.get("action")
        if not isinstance(action, str) or not action or action == "stop":
            raise ContractError("native parser cannot implicitly submit or invent stop")
        source = "model" if action == requested else "native_fallback"
        proposal = state.proposal(step, action, source, frame, aux)
        proposal["requested_action"] = parsed["action"]
        before_pos, before_quat = pos.copy(), quat.copy()
        pos, quat, result = pipeline.execute_action(task, env, payload, camera_info, pos, quat,
            action, task_state=task_state, step=step, step_image_dir=step_image_dir)
        state.executed(proposal, result)
        entry = {"step": step, "action": action, "requested_action": parsed["action"],
                 "action_source": source, "execution_status": "executed",
                 "reasoning": native.get("reasoning", ""), "image": frame.name,
                 "camera": {"position": before_pos.tolist(), "quaternion_xyzw": before_quat.tolist()},
                 "action_result": result, "extra_image_paths": result.get("extra_image_paths") or [],
                 "goal_feedback": deepcopy(state.previous_transition), "auxiliary": aux,
                 "raw_output": raw, "finish_reason": finish}
        history.append(entry)

        # The native slope task owns this temporal-image followup. Keep its
        # invocation and ordered frames, but never revive confidence stops
        # or answer/confidence fields in continuing history.
        def post_action_decision(frame_paths, question):
            if hasattr(model_client, "context"):
                model_client.context(step, "task_followup")
            follow_prompt = (task_prompt + "\n" + contract + "\n" + question +
                "\nPOST-ACTION REVIEW: These are the original ordered physical rollout frames. "
                "For THIS followup return exactly action, answer, reasoning, and outcome_review "
                "(the same three review fields). If ready, use action=stop and the actual answer. "
                "Otherwise use action=null and answer=null, with your review and reasoning. "
                "This null is a review-only marker, not an environment action. Do not propose "
                "a camera/physical action or provisional answer here. No goal_update or "
                "expected_visible_change in this followup. The next ordinary decision selects an action. "
                "Missing before/after images mean prediction_check=unclear.\nOBSERVATION_LOOP_STATE\n")
            # The post-action CURRENT is a rollout frame, not necessarily the
            # navigation camera. Never claim a supplied before image falsely.
            follow_state = state.public(step, config.max_steps)
            transition = follow_state["previous_transition"]
            transition["before_image_supplied"] = frame in frame_paths
            transition["after_image_supplied"] = bool(frame_paths)
            transition["after_frame_id"] = str(frame_paths[-1]) if frame_paths else None
            summary = "\n".join(f"Step {h['step']}: action={h['action']} reasoning={h['reasoning']} "
                      f"result={json.dumps(public_result(h.get('action_result')))}" for h in history[:-1])
            follow_contents = ["Action history so far:\n" + summary, *frame_paths,
                               follow_prompt + json.dumps(follow_state)]
            def followup_contract(answer):
                validate_submission(answer, submission_domain)
            answer, text, finish_reason = ask_within_contract(calls, "task_followup", follow_contents,
                response_schema(native_schema, followup=True, submission_domain=submission_domain),
                followup_contract)
            if answer.get("action") == "stop":
                submitted = explicit_submission(answer, parse)
                return {"final_answer": {**submitted, "answer_step": step, "steps": step,
                                         "stopped_by": "post_action_explicit_stop"},
                        "history_update": {"post_action_submission": {**submitted, "raw_output": text}}}
            if set(answer) != {"action", "answer", "reasoning", "outcome_review"} or answer["action"] is not None:
                raise ContractError("task followup must submit stop or return a null-action review")
            require_unsubmitted_answer(answer)
            return {"history_update": {"post_action_review": answer["outcome_review"],
                                       "raw_output_post_action": text, "finish_reason_post_action": finish_reason}}

        # Only the opt-in branch in the existing hook uses this callback.
        calls.post_action_decision = post_action_decision
        post = pipeline.task_post_action_query(task, calls, payload, camera_info, frame,
                    history, result, config, task_state, reference_image_paths=references)
        update = post.get("history_update", {})
        if any(k in update for k in ("answer", "confidence")):
            raise ContractError("task hook attempted to restore intermediate answer/confidence")
        entry.update(update)
        if post.get("final_answer"):
            if post["final_answer"].get("stopped_by") != "post_action_explicit_stop":
                raise ContractError("task hook attempted a non-explicit final answer")
            final = post["final_answer"]
            break
        if post.get("should_stop"):
            raise ContractError("unadapted environment-terminal hook; refusing implicit answer")
    if final is None:
        raise ContractError("episode ended without explicit submission")
    return final, history, pos, quat, metadata()
