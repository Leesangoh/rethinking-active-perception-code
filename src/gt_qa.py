"""GT-view condition: answer benchmark questions from pre-rendered GT views with a
single forced-choice model call, no live simulation and no exploration.

Per question, the model receives the task's reference images (if any), then the GT
views that the root manifest of the ESI-Bench passive GT renderer lists for the
question (manifest order, endpoint-uniform subsample, at most 28 images including references), the task's
system prompt and its final-answer prompt. The answer is parsed and scored by the task
module.

    OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=EMPTY \\
    python -u src/gt_qa.py --manifest questions.jsonl \\
        --dataset-root dataset/json_clean --author-manifest-root gt_views \\
        --results-root results/gt_non_thinking --preset qwen-instruct

GT Non-thinking uses ``--preset qwen-instruct``; GT Answer-only uses
``--preset qwen-thinking --reasoning-effort xhigh``. Each manifest line is
``{"task": <task name>, "metadata": <question JSON: absolute, relative to
--dataset-root, or dataset/json_clean/... as in manifests/>}``. unobserved_change reads its reference images from
``ESI_UC_REFERENCE_ROOT`` (see the task module).

Answers are written to their own results root, one ``*_answer.json`` per question.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from openai import OpenAI

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "active_explore"))

import pipeline  # noqa: E402
from gt_author_manifest import select_author_views, source_key  # noqa: E402
from models.gpt import extract_json_object, image_url_part  # noqa: E402

MAX_IMAGES = 28  # total image budget per prompt (reference images + GT views)
_print_lock = threading.Lock()

PRESETS = {
    # Non-thinking sampling (GT Non-thinking).
    "qwen-instruct": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                      "presence_penalty": 1.5, "repetition_penalty": 1.0,
                      "thinking": False, "effort": None, "max_tokens": 4096},
    # Thinking sampling (GT Answer-only with --reasoning-effort xhigh).
    # Thinking needs headroom: the trace and the answer share max_tokens.
    "qwen-thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                      "presence_penalty": 0.0, "repetition_penalty": 1.0,
                      "thinking": True, "effort": None, "max_tokens": 16384},
}


# --------------------------------------------------------------------------- model client
# Client of the GT condition. It uses JSON mode without a schema, sends reasoning_effort
# as a top-level field,
# retries a rejected request once without temperature/top_p, retries an empty answer
# once with thinking disabled, and parses the answer leniently, with a fallback answer
# when no JSON can be recovered.

def extract_partial_json_fields(raw_text: str) -> dict[str, Any] | None:
    """Recover simple scalar fields when a model response is cut off mid-JSON."""
    raw = raw_text or ""
    recovered: dict[str, Any] = {}
    for key in ("action", "answer", "reasoning"):
        match = re.search(rf'"{key}"\s*:\s*"([^"]*)', raw, flags=re.DOTALL)
        if match:
            recovered[key] = match.group(1).strip()
    confidence = re.search(r'"confidence"\s*:\s*(-?\d+(?:\.\d+)?)', raw)
    if confidence:
        try:
            recovered["confidence"] = float(confidence.group(1))
        except ValueError:
            pass
    return recovered or None


def parse_json_response(raw_text: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = (raw_text or "").strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) >= 2:
            raw = parts[1].strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = extract_json_object(raw)
    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    if isinstance(parsed, dict):
        return parsed
    partial = extract_partial_json_fields(raw)
    if partial is not None:
        output = dict(fallback or {})
        output.update(partial)
        return output
    output = dict(fallback or {})
    output.setdefault("raw_response", raw)
    output.setdefault("error", "JSON parse failed")
    return output


class AnswerClient:
    """OpenAI-compatible chat client; the endpoint comes from OPENAI_BASE_URL."""

    def __init__(self, model: str):
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("Missing API key. Set OPENAI_API_KEY (any value for a local server).")
        self.client = OpenAI(api_key=key)
        self.model = model

    def generate_json(
        self,
        contents: list[Any],
        system_instruction: str,
        max_output_tokens: int,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        min_p: float | None,
        presence_penalty: float | None,
        repetition_penalty: float | None,
        enable_thinking: bool,
        reasoning_effort: str | None,
        fallback: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str]:
        user_content = [
            image_url_part(item) if isinstance(item, Path) else {"type": "text", "text": str(item)}
            for item in contents
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ],
            "max_completion_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
            "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        }
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if presence_penalty is not None:
            kwargs["presence_penalty"] = presence_penalty
        # top_k, min_p and repetition_penalty are vLLM extensions and travel in extra_body.
        for key, val in (("top_k", top_k), ("min_p", min_p),
                         ("repetition_penalty", repetition_penalty)):
            if val is not None:
                kwargs["extra_body"][key] = val
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception:
            # Some servers reject custom sampling values; retry once without them.
            kwargs.pop("temperature", None)
            kwargs.pop("top_p", None)
            response = self.client.chat.completions.create(**kwargs)
        if not (response.choices[0].message.content or "").strip():
            # Thinking used up the token budget: retry once without thinking so that a
            # blank never reaches scoring.
            print("[gt_qa] empty answer: retrying with thinking off", flush=True)
            kwargs["extra_body"] = dict(kwargs.get("extra_body") or {})
            kwargs["extra_body"]["chat_template_kwargs"] = {"enable_thinking": False}
            kwargs.pop("reasoning_effort", None)
            response = self.client.chat.completions.create(**kwargs)

        choice = response.choices[0]
        raw_text = (choice.message.content or "").strip()
        finish_reason = str(getattr(choice, "finish_reason", None))
        # The thinking trace arrives either in a separate field (vLLM reasoning parser:
        # `reasoning`, or `reasoning_content` in older builds) or inline as
        # <think>...</think>. It is kept in raw_text; the answer JSON is parsed from the
        # remainder only.
        thinking = str(getattr(choice.message, "reasoning", None)
                       or getattr(choice.message, "reasoning_content", None) or "").strip()
        content_for_parse = raw_text
        if "<think>" in content_for_parse:
            pre, _, rest = content_for_parse.partition("<think>")
            think_body, closed, post = rest.partition("</think>")
            thinking = (thinking + "\n" + think_body.strip()).strip()
            content_for_parse = (pre + post).strip() if closed else pre.strip()
        if finish_reason == "length" and not content_for_parse:
            print("[gt_qa] WARNING: completion hit token limit with no answer content", flush=True)
        if thinking:
            raw_text = f"<think>{thinking}</think>\n{content_for_parse}".strip()
        return parse_json_response(content_for_parse, fallback=fallback), raw_text, finish_reason


# --------------------------------------------------------------------------- prompts
# For long_term_navigation and regional_boundary the GT condition uses the prompts
# built below, which omit the task rules and route-step blank labels of the task modules.
GT_PROMPT_TASKS = {"long_term_navigation", "regional_boundary"}


def gt_cognitive_mapping_prompts(task_module, payload: dict, threshold: float,
                                 min_steps: int) -> tuple[str, str]:
    """System prompt (before answer candidates) and final-answer prompt."""
    common = task_module.common
    ctx = common.get_task_context(payload, task_label=task_module.TASK_LABEL,
                                  task_focus=task_module.TASK_FOCUS)
    normalized_options = common.normalize_options(ctx["options"])
    if (isinstance(normalized_options, list) and normalized_options
            and all(isinstance(item, list) for item in normalized_options)):
        system_answer = force_answer = '"<step_1_choice> | <step_2_choice> | ..."'
    else:
        system_answer, force_answer = '"<best answer or not sure>"', '"<best answer>"'
    option_lines = common.build_option_lines(ctx["options"])
    system = [
        "You are an embodied spatial reasoning agent exploring a 3D indoor scene for a cognitive mapping task.",
        f"Small task: {ctx['small_task']}",
        f"Question: {ctx['question']}",
        *option_lines,
        "",
        "You will receive recent views followed by the CURRENT view (always last).",
        "Output EXACTLY one JSON object and nothing else:",
        "{",
        '  "action": "<move_forward|move_backward|move_left|move_right|move_up|move_down|turn_left|turn_right|turn_up|turn_down|stop>",',
        '  "reasoning": "<brief explanation>",',
        f'  "answer": {system_answer},',
        '  "confidence": <float 0.0-1.0>',
        "}",
        "",
        "Rules:",
        "  - Output ONLY valid JSON.",
        "  - Use exploration actions when the current view is insufficient.",
        "  - Past views are supporting context; decide primarily from the current image plus accumulated evidence.",
        "  - When the task has multiple steps, keep the answer order aligned with the steps and separate choices with ' | '.",
        f"  - Before step {min_steps}, confidence should usually remain <= 0.5 unless the answer is extremely obvious.",
        f"  - Do not stop early unless confidence is at least {threshold:.2f} or there is no useful exploration left.",
        "  - Prefer moves and turns that expose room identity, adjacency, passages, and room-layout cues.",
    ]
    if ctx["task_focus"]:
        system.insert(3, f"Focus: {ctx['task_focus']}")
    force = [
        "Exploration budget is exhausted.",
        f"Question: {ctx['question']}",
        *option_lines,
        "You must output one final answer.",
        "Do not answer 'not sure'.",
        "Output EXACTLY one JSON object and nothing else:",
        "{",
        f'  "answer": {force_answer},',
        '  "confidence": <float 0.0-1.0>,',
        '  "reasoning": "<brief explanation>"',
        "}",
    ]
    return "\n".join(system), "\n".join(force)


def build_prompts(task_module, payload: dict, camera_info: dict, task_state: dict) -> tuple[str, str]:
    """The task's system prompt (question text and answer vocabulary) and final-answer prompt."""
    if getattr(task_module, "TASK_NAME", None) in GT_PROMPT_TASKS:
        system_prompt, prompt = gt_cognitive_mapping_prompts(task_module, payload, threshold=0.0, min_steps=0)
        return system_prompt + pipeline.format_answer_options(payload), prompt
    system_prompt = pipeline.task_build_system_prompt(
        task_module, payload, threshold=0.0, min_steps=0,
        camera_info=camera_info, task_state=task_state)
    prompt = pipeline.task_build_force_choice_prompt(task_module, payload, camera_info, task_state)
    return system_prompt, prompt


# --------------------------------------------------------------------------- one question
def question_path(entry: dict, dataset_root: Path) -> Path:
    return dataset_root / source_key(entry["metadata"], dataset_root)


def output_path(entry: dict, results_root: Path, dataset_root: Path) -> Path:
    meta_path = question_path(entry, dataset_root)
    return (results_root / entry["task"] / f"{meta_path.parent.parent.name}__{meta_path.parent.name}"
            / (meta_path.stem + "_answer.json"))


def run_question(entry: dict, args, model: AnswerClient, sampling: dict) -> dict:
    meta_path = question_path(entry, args.dataset_root)
    task = entry["task"]
    row = json.loads(meta_path.read_text())
    payload = pipeline.payload_from_hf_row(row)
    task_module = pipeline.load_task_module_for_payload(task, payload)

    # Only the task hooks read this config (unobserved_change resolves dataset images
    # against json_root); the loop settings are unused here.
    config = pipeline.ActiveExploreConfig(
        metadata=meta_path, task=task, question_index=0,
        json_root=args.dataset_root, results_root=args.results_root,
        step_image_root=args.step_image_root,
        provider="gpt", model=args.model, api_key=None,
        max_steps=1, min_steps=0, threshold=0.0, max_new_tokens=4096,
        temperature=0.0, top_p=1.0, robot="R1", overwrite=False,
    )
    task_state = pipeline.task_preprocess(task_module, payload, meta_path, config)
    if task_state.get("skip_reason"):
        return {"task": task, "skipped": True, "skip_reason": task_state["skip_reason"],
                "source_json": str(meta_path)}

    _, _, camera_info = task_module.initial_camera(payload)
    refs = pipeline.task_reference_image_paths(task_module, payload, task_state) or []
    views = select_author_views(
        args.author_manifest_root,
        meta_path,
        args.dataset_root,
        reference_count=sum(1 for path in refs if Path(path).exists()),
        max_prompt_images=MAX_IMAGES,
    )
    if not views and not refs:
        return {"task": task, "skipped": True, "skip_reason": "no_gt_views",
                "source_json": str(meta_path)}

    # The task's system prompt carries the question text and answer vocabulary (the
    # active loop always sends it); without it several tasks' terse final-answer prompts
    # leave the model blind to the option names.
    system_prompt, prompt = build_prompts(task_module, payload, camera_info, task_state)
    contents: list = []
    for i, r in enumerate(refs, start=1):
        if Path(r).exists():
            contents += [f"[QUESTION REFERENCE IMAGE {i}]", Path(r)]
    budget = MAX_IMAGES - sum(1 for c in contents if isinstance(c, Path))
    for i, v in enumerate(views[:max(budget, 0)], start=1):
        # The label includes the source filename: the benchmark's own question assets
        # (image_paths_json) expose names like target_closeup_002.png.
        if v.name == "question.png":
            label = "[QUESTION IMAGE \u2014 the exact image the question text refers to]"
        else:
            label = f"[GT VIEW {i}: {v.name}]"
        contents += [label, v]
    contents.append(prompt)

    parsed, raw_text, _ = model.generate_json(
        contents=contents,
        system_instruction=system_prompt + "\nReturn exactly one valid JSON object and nothing else.",
        max_output_tokens=sampling["max_tokens"],
        enable_thinking=sampling["thinking"],
        reasoning_effort=sampling["effort"],
        temperature=sampling["temperature"], top_p=sampling["top_p"],
        top_k=sampling["top_k"], min_p=sampling["min_p"],
        presence_penalty=sampling["presence_penalty"],
        repetition_penalty=sampling["repetition_penalty"],
        fallback={"answer": "not sure", "confidence": 0.0},
    )
    final_answer = pipeline.task_parse_model_output(task_module, parsed, payload, task_state)
    result = pipeline.task_score(task_module, payload, final_answer, camera_info, task_state)
    result.update({
        "task": task, "scene": payload.get("scene"), "room": payload.get("room"),
        "question_id": task_module.question_id(payload, meta_path),
        "source_json": str(meta_path), "model": args.model,
        "final_answer": final_answer, "raw_text": raw_text,
    })
    return result


# --------------------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path, help="question manifest (jsonl)")
    ap.add_argument("--dataset-root", required=True, type=Path,
                    help="ESI-Bench dataset/json_clean directory")
    ap.add_argument("--author-manifest-root", required=True, type=Path,
                    help="GT view root written by the passive GT renderer (holds manifest.jsonl)")
    ap.add_argument("--results-root", required=True, type=Path)
    ap.add_argument("--step-image-root", type=Path, default=None,
                    help="scratch directory handed to task hooks (default: <results-root>/_steps)")
    ap.add_argument("--model", default="qwen3.8-27b", help="served model name")
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True,
                    help="qwen-instruct = Non-thinking, qwen-thinking = thinking enabled")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "xhigh"], default="xhigh",
                    help="reasoning effort with --preset qwen-thinking (GT Answer-only: xhigh)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.step_image_root is None:
        args.step_image_root = args.results_root / "_steps"
    sampling = dict(PRESETS[args.preset])
    if sampling["thinking"]:
        sampling["effort"] = args.reasoning_effort
    print(f"[gt_qa] model={args.model} preset={args.preset} sampling={sampling}", flush=True)

    entries = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    jobs = [(entry, output_path(entry, args.results_root, args.dataset_root)) for entry in entries]
    model = AnswerClient(model=args.model)
    done = fail = skip = 0

    def work(job: tuple[dict, Path]) -> None:
        nonlocal done, fail, skip
        entry, out = job
        if out.exists():
            with _print_lock:
                done += 1
            return
        try:
            result = run_question(entry, args, model, sampling)
        except Exception as exc:  # noqa: BLE001 - per-question isolation
            result = {"task": entry["task"], "source_json": entry["metadata"],
                      "error": f"{type(exc).__name__}: {exc}", "correct": False}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=True, default=str))
        with _print_lock:
            if result.get("error"):
                fail += 1
            elif result.get("skipped"):
                skip += 1
            else:
                done += 1
            n = done + fail + skip
            if n % 20 == 0 or n == len(entries):
                print(f"[gt_qa] {n}/{len(entries)} done={done} skip={skip} err={fail}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, jobs))
    print(f"[gt_qa] FINISHED done={done} skip={skip} err={fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
