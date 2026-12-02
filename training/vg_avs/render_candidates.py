"""Plan camera outcome jobs, or render them with a restored SimHandle.

The simulator factory is a context manager factory(state, work_dir) yielding the
shared SimHandle AFTER rebuilding the task and replaying state['prefix'].
This keeps simulator setup and asset paths out of the data tools
(see runtime.ReplayFactory).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

from common import CAMERA_ACTIONS, read_jsonl, relative, resolve, validate_states, write_row


def candidate_jobs(states):
    for state in states:
        for action in CAMERA_ACTIONS:
            if action in state["actions"]:
                yield {"job_id": state["state_id"] + "_" + action, "state_id": state["state_id"],
                       "action": action, "split": state["split"]}


def pose_matches(pos, quat, expected, tolerance=1e-4):
    q, target = np.asarray(quat), np.asarray(expected["quaternion_xyzw"])
    return bool(np.allclose(pos, expected["position"], atol=tolerance, rtol=0)
                and min(np.linalg.norm(q - target), np.linalg.norm(q + target)) <= tolerance)


def validate_job(job, state):
    if job["action"] not in CAMERA_ACTIONS or job["action"] not in state["actions"]:
        raise ValueError("Only native camera candidates are pre-scored")


def render_state(sim, state, jobs, output_dir):
    """The caller restores the *whole* state, including prior physical actions.

    SimHandle.preview restores the state after each candidate. Camera checks
    detect mispositioned factories or preview implementations before scoring.
    """
    if not pose_matches(*sim.camera_pose(), state["camera"]):
        raise ValueError("Restored camera disagrees with the stored query state")
    for job in jobs:
        validate_job(job, state)
        destination = Path(output_dir) / (job["job_id"] + ".png")
        preview = sim.preview(job["action"], destination)
        if not pose_matches(*sim.camera_pose(), state["camera"]):
            raise RuntimeError("SimHandle.preview failed to restore the query camera")
        if preview.action != job["action"]:
            raise ValueError("Preview action differs from requested job")
        if preview.ok and not Path(preview.image_path).is_file():
            raise FileNotFoundError(preview.image_path)
        yield {**job, "ok": bool(preview.ok), "image": relative(preview.image_path)}


def load_factory(value):
    module, name = value.rsplit(":", 1)
    return getattr(importlib.import_module(module), name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "render"))
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--max-states", type=int, help="optional deterministic subset of states")
    parser.add_argument("--max-questions", type=int, help="render budget by question: all states of N questions (each "
                        "question's states share one scene load and one trajectory replay)")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--sim-factory", default="runtime:sim_factory",
                        help="module:factory; context manager that restores the query state (see runtime.ReplayFactory)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--outcomes", type=Path)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards or (args.max_states is not None and args.max_states < 1):
        parser.error("Invalid shard or state limit")
    states = validate_states(list(read_jsonl(args.states)), args.split)
    states = sorted(states, key=lambda s: s["state_id"])
    if args.max_states:
        states = states[:args.max_states]
    if args.max_questions:
        # A fixed hash order of the question keys picks the questions and assigns them to shards.
        qhash = lambda key: hashlib.sha256(key.encode()).hexdigest()
        keep = set(sorted({s["question_key"] for s in states}, key=qhash)[:args.max_questions])
        # Whole questions per shard, in trajectory order, so each replay extends the previous one.
        states = sorted((s for s in states if s["question_key"] in keep),
                        key=lambda s: (s["scene"], s["question_key"], s["episode_dir"], s["step"]))
        states = [s for s in states if int(qhash(s["question_key"])[:16], 16) % args.shards == args.shard]
    else:
        # Shard by state_id, so all candidates of a state are rendered by one process.
        states = [s for s in states if int(s["state_id"][:16], 16) % args.shards == args.shard]
    if args.mode == "plan":
        args.jobs.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with args.jobs.open("w") as stream:
            for job in candidate_jobs(states):
                write_row(stream, job)
                count += 1
        print(json.dumps({"states": len(states), "camera_jobs": count, "jobs": str(args.jobs)}))
        return
    if not args.sim_factory or not args.output_dir or not args.outcomes:
        parser.error("render requires --sim-factory, --output-dir and --outcomes")
    factory = load_factory(args.sim_factory)
    jobs_by_state = {}
    for job in read_jsonl(args.jobs):
        jobs_by_state.setdefault(job["state_id"], []).append(job)
    done = {}
    if args.outcomes.exists():
        for outcome in read_jsonl(args.outcomes):
            done[outcome["job_id"]] = outcome
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.outcomes.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.outcomes.open("a") as stream:
            for state in sorted(states, key=lambda s: (s["episode_dir"], s["step"])):
                jobs = []
                for job in jobs_by_state.get(state["state_id"], []):
                    validate_job(job, state)
                    previous = done.get(job["job_id"])
                    if previous and previous.get("ok") and resolve(previous["image"]).is_file():
                        continue
                    jobs.append(job)
                if not jobs:
                    continue
                work_dir = args.output_dir / state["state_id"]
                work_dir.mkdir(parents=True, exist_ok=True)
                with factory(state, work_dir) as sim:
                    for outcome in render_state(sim, state, jobs, args.output_dir):
                        write_row(stream, outcome)
                        stream.flush()
    finally:
        if hasattr(factory, "close"):
            factory.close()


if __name__ == "__main__":
    main()
