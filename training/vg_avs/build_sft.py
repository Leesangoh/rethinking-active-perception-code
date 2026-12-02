"""Build pose-labelled action examples from stored training-scene episodes.

No simulator or model requests. The training-pool manifest includes the
validation questions. Their states and examples are written only to the val_*
files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from common import (ACTOR_ROOT, CAMERA_ACTIONS, RELEASE_ROOT, decode, digest, is_test_scene, load_file_module,
                    native_modules, policy, question_key, read_jsonl, relative, write_row)
from poses import camera_label, primitive_pose, valid_pose

# Final-answer verdicts follow the Table 2 scoring rules.
scoring = load_file_module("esi_scoring", RELEASE_ROOT / "evaluation/scoring.py")


def normalize_answer(value):
    return " ".join(str(value).lower().replace("_", " ").split())


def answer_spec(record, answer, task, answer_domain):
    """Match the actor's public domain, including permutations and route blanks."""
    public = answer.get("options") or decode(record.get("options_json")) or record.get("options")
    options = answer_domain({"options": public}, task)["enum"]
    gt = answer.get("ground_truth", decode(record.get("answer")))
    question = answer.get("question") or record.get("question") or record.get("_question")
    if task == "rigid_containment":
        # Stored actor scores refer to one containee, while the HF answer can
        # contain several objects. gt_display uses disambiguated native names.
        choices = answer.get("container_choices") or []
        if choices:
            options = [c["display"] for c in choices]
        gt = answer.get("gt_display") or gt
        native = decode(record.get("metadata_json")) or record
        item = normalize_answer(native.get("containee", {}).get("cat", ""))
        if not isinstance(gt, str):
            entries = gt if isinstance(gt, list) else []
            gt = next((v["value"] for v in entries if normalize_answer(v.get("_key")) == item), None)
        if not isinstance(gt, str) or not item:
            raise ValueError("Cannot resolve the native rigid-containment target")
        question = "Which container does the {} best fit inside?".format(item)
    if task == "stacking_stability":
        gt = decode(gt)
        if not isinstance(gt, list) or not all(isinstance(order, list) for order in gt):
            raise ValueError("Stacking GT must be a list of stable orders")
        answers = [" ".join("{}) {}".format(i, v) for i, v in enumerate(order, 1)) for order in gt]
    else:
        answers = [gt]
    def canonical(value):
        text = normalize_answer(value)
        if task == "geometric_configuration" and text.endswith(" triangle"):
            text = text[:-len(" triangle")]
        return text
    expected = {canonical(v) for v in answers if v is not None}
    indices = [i for i, option in enumerate(options) if canonical(option) in expected]
    if not question or not indices:
        raise ValueError("Ground truth does not match the public answer domain: {} / {}".format(gt, options))
    return question, options, indices


def target_views(record):
    """Target camera poses: the question's gt_camera_poses, else its camera_poses."""
    views = record.get("gt_camera_poses")
    if not isinstance(views, list) or not views:
        native = decode(record.get("metadata_json")) or record
        views = native.get("camera_poses", [])
        if not isinstance(views, list):
            views = []
    targets, seen = [], set()
    for index, view in enumerate(views):
        pose = valid_pose(view.get("camera_pose", view))
        if pose is None:
            continue
        # Dynamic GT sequences repeat camera poses; each distinct pose is kept once.
        pose_key = (*pose["position"], *pose["quaternion_xyzw"])
        if pose_key not in seen:
            targets.append({"view_id": view.get("view_id", view.get("_key", str(index))), "camera_pose": pose})
            seen.add(pose_key)
    return targets


def stored_action_prompt(episode):
    """The task prompt with the action menu, from the episode's stored model requests."""
    for path in sorted((episode / "model_calls").glob("call_*.json")):
        call = json.loads(path.read_text())
        if call.get("kind") != "ordinary":
            continue
        for attempt in call.get("attempts", []):
            for message in attempt.get("request", {}).get("messages", []):
                content = message.get("content", [])
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                for part in content:
                    text = part.get("text", "")
                    if "move_forward" in text and "turn_down" in text:
                        return text
    raise ValueError("No action menu in the stored model requests of " + str(episode))


def iter_query_states(answer, episode):
    """History camera is BEFORE its action, paired with that row's step image.

    A history row without a camera (a stop in the goals_review loop) takes the
    camera after the previous action when it is known, or the answer record's
    start_pose at step 1.
    """
    pose = valid_pose(answer.get("start_pose"))
    prefix = []
    history = sorted(answer.get("history", []), key=lambda h: h.get("step", 0))
    if history and history[0].get("step", 0) > 1 and pose and (episode / "step_001.png").is_file():
        yield {"step": 1, "camera": pose, "image_path": episode / "step_001.png",
               "prefix": [], "observed_action": None, "dispatched": False}
    seen_steps = set()
    for row in history:
        step = row.get("step")
        if not isinstance(step, int) or step < 1 or step in seen_steps:
            continue
        seen_steps.add(step)
        before = valid_pose(row.get("camera")) or pose
        image_name = Path(row.get("image") or "step_{:03d}.png".format(step)).name
        path = episode / image_name
        action = row.get("action")
        result = row.get("action_result") or {}
        dispatched = bool(action and action != "stop" and result.get("handled") is not False)
        if before and path.is_file():
            yield {"step": step, "camera": before, "image_path": path,
                   "prefix": list(prefix), "observed_action": action, "dispatched": dispatched}
        if before and dispatched:
            prefix.append({"step": step, "action": action, "camera": before})
            pose = valid_pose(result)
            if pose is None and action in CAMERA_ACTIONS:
                pose = primitive_pose(before, action)
            # Never assume a physical command left the camera unchanged.
            # The next explicit history camera can recover a missing pose.
        else:
            pose = before


def label_query(query, targets, actions, correct, yaw_weight=0.25, pitch_weight=0.25, include_non_improving=False):
    label = camera_label(query["camera"], targets, yaw_weight, pitch_weight)
    physical = (correct and query.get("dispatched") and query["observed_action"] in actions
                and query["observed_action"] not in CAMERA_ACTIONS)
    if physical:
        label.update(label=query["observed_action"], label_source="correct_trajectory_physical")
    elif label["pose_gain"] > 1e-8 or include_non_improving:
        label["label_source"] = "gt_pose_camera"
    else:
        return None
    return label


def read_manifest(path):
    """Manifest rows with the actor's task names.

    Manifests may spell the stacking task with its alias 'stacking_&_stability';
    the actor's native action domain expects 'stacking_stability'.
    """
    for row in read_jsonl(path):
        yield {**row, "task": "stacking_stability"} if row.get("task") == "stacking_&_stability" else row


def answer_correct(answer, task, key):
    if answer.get("error") or answer.get("skipped"):
        return False
    return bool(scoring.rigid_correct(answer) if task == "rigid_containment"
                else scoring.normalized_correct(answer, key))


def run_index(root):
    """Question key -> {"answer_file", "episode_dir"} for one tools/run_manifest.py output directory.

    Each answer record's step_image_dir is its episode directory.
    """
    index = {}
    for path in sorted(root.rglob("*_answer.json")):
        if "trajectories" in path.relative_to(root).parts:
            continue
        record = json.loads(path.read_text())
        if record.get("error") or not record.get("step_image_dir"):
            continue
        try:
            key = question_key(record.get("source_json", ""))
        except ValueError:
            continue
        index[key] = {"key": key, "answer_file": str(path.relative_to(root)),
                      "episode_dir": record["step_image_dir"]}
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True,
                        help="training-pool manifest (task, metadata rows), validation questions included")
    parser.add_argument("--val", type=Path, required=True, help="validation manifest, a subset of --train")
    parser.add_argument("--actor-root", type=Path, default=ACTOR_ROOT)
    parser.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="output directories of tools/run_manifest.py runs on the training pool")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--yaw-weight", type=float, default=0.25, help="metres per radian")
    parser.add_argument("--pitch-weight", type=float, default=0.25, help="metres per radian")
    parser.add_argument("--include-non-improving", action="store_true", help="also imitate least-bad actions at GT/local minima")
    args = parser.parse_args()
    train = list(read_manifest(args.train))
    keys = {question_key(r["metadata"]) for r in train}
    val_keys = {question_key(r["metadata"]) for r in read_manifest(args.val)}
    if len(keys) != len(train) or not val_keys <= keys or any(is_test_scene(Path(k).parts[2]) for k in keys):
        raise ValueError("Invalid training/validation manifests or test-scene leakage")
    public_actions, answer_domain = native_modules(args.actor_root)
    runs = [(root, run_index(root)) for root in args.runs]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from contextlib import ExitStack
    counts, labels, kinds, task_counts = Counter(), Counter(), Counter(), Counter()
    issues, coverage = [], {"train": set(), "val": set()}
    with ExitStack() as stack:
        streams = {name: stack.enter_context((args.output_dir / (name + ".jsonl")).open("w"))
                   for name in ("train_sft", "val_sft", "train_states", "val_states")}
        for row in train:
            key, task = question_key(row["metadata"]), row["task"]
            partition = "val" if key in val_keys else "train"
            record = json.loads((args.actor_root / "dataset/json_clean" / key).read_text())
            targets = target_views(record)
            if not targets:
                issues.append({"question_key": key, "reason": "no_valid_gt_pose"})
                continue
            for root, index in runs:
                entry = index.get(key)
                if entry is None or not (root / entry["answer_file"]).is_file():
                    counts["missing_answer"] += 1
                    continue
                episode = root / entry["episode_dir"]
                episode_dir = relative(episode)
                answer = json.loads((root / entry["answer_file"]).read_text())
                try:
                    actions = public_actions(task, stored_action_prompt(episode))[0]["enum"]
                    question, options, correct_indices = answer_spec(record, answer, task, answer_domain)
                except (ValueError, OSError) as exc:
                    issues.append({"question_key": key, "episode_dir": episode_dir, "detail": str(exc)})
                    continue
                correct = answer_correct(answer, task, key)
                for query in iter_query_states(answer, episode):
                    # Deterministic state id: joins jobs, outcomes and scores, and assigns shards.
                    state_id = digest([key, episode_dir, query["step"], query["camera"], query["prefix"]])
                    row_out = {
                        "state_id": state_id, "question_key": key, "scene": Path(key).parts[2], "task": task,
                        "split": partition, "step": query["step"], "image": relative(query["image_path"]),
                        "question": question, "options": options, "correct_indices": correct_indices,
                        "actions": actions, "camera": query["camera"], "prefix": query["prefix"],
                        "episode_dir": episode_dir, "answer_file": relative(root / entry["answer_file"]),
                    }
                    write_row(streams[partition + "_states"], row_out)
                    counts[partition + "_states"] += 1
                    label = label_query(query, targets, actions, correct, args.yaw_weight,
                                        args.pitch_weight, args.include_non_improving)
                    if label is None:
                        counts[partition + "_non_improving_camera_skipped"] += 1
                        continue
                    kind = label["label_source"]
                    prompt = policy.policy_messages(question, options, actions)
                    completion = [{"role": "assistant", "content": json.dumps({"action": label["label"]}, separators=(",", ":"))}]
                    example = {**row_out, "label": label["label"], "label_source": kind, "prompt": prompt,
                               "completion": completion, "images": [row_out["image"]]}
                    write_row(streams[partition + "_sft"], example)
                    labels[partition + "/" + label["label"]] += 1
                    kinds[partition + "/" + kind] += 1
                    task_counts[partition + "/" + task] += 1
                    counts[partition + "_sft"] += 1
                    coverage[partition].add(key)
            counts["questions_processed"] += 1
    report = {"counts": dict(counts), "labels": dict(sorted(labels.items())), "label_sources": dict(kinds),
              "sft_per_task": dict(task_counts), "sft_questions": {k: len(v) for k, v in coverage.items()},
              "issues": issues}
    (args.output_dir / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "issues"}, indent=2))
    print("Preparation issues: {} (see build_report.json)".format(len(issues)))


if __name__ == "__main__":
    main()
