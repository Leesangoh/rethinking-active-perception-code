"""Score rendered outcomes with the shared frozen, reasoning-off ReaderClient."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import read_jsonl, resolve, validate_states, write_row
from render_candidates import load_factory, validate_job


def outcome_score(reader, state, outcome):
    if not outcome.get("ok"):
        return {**outcome, "scored": False, "correctness": 0, "correct_probability": 0.0}
    probabilities = [float(p) for p in reader.option_distribution(
        [resolve(outcome["image"])], state["question"], state["options"])]
    if len(probabilities) != len(state["options"]) or any(not math.isfinite(p) or p < 0 for p in probabilities):
        raise ValueError("Invalid frozen-reader distribution")
    total = sum(probabilities)
    if abs(total - 1) > 1e-5:
        raise ValueError("Frozen-reader probabilities are not normalized")
    indices = set(state["correct_indices"])
    if not indices or any(not isinstance(i, int) or i < 0 or i >= len(probabilities) for i in indices):
        raise ValueError("Invalid correct-answer indices")
    prediction = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {**outcome, "scored": True, "probabilities": probabilities,
            "correct_probability": sum(probabilities[i] for i in indices),
            "prediction_index": prediction, "correctness": int(prediction in indices)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--reader-factory", default="runtime:reader_factory",
                        help="module:factory returning the shared frozen ReaderClient (reasoning OFF)")
    args = parser.parse_args()
    states = {s["state_id"]: s for s in validate_states(list(read_jsonl(args.states)), args.split)}
    outcomes = {}
    for path in args.outcomes:
        for outcome in read_jsonl(path):
            outcomes[outcome["job_id"]] = outcome
    existing = {}
    if args.output.exists():
        existing = {r["job_id"]: r for r in read_jsonl(args.output)}
    # Construct the client only on this explicit scoring CLI path. Importing
    # the module or preparing jobs never contacts a model endpoint.
    reader = load_factory(args.reader_factory)()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("a") as stream:
        for job_id, outcome in outcomes.items():
            state = states[outcome["state_id"]]
            validate_job(outcome, state)
            previous = existing.get(job_id)
            if previous and previous.get("scored"):
                continue
            write_row(stream, outcome_score(reader, state, outcome))
            stream.flush()
            count += 1
    print(json.dumps({"new_scores": count, "output": str(args.output)}))


if __name__ == "__main__":
    main()
