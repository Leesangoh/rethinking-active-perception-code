#!/usr/bin/env python3
"""Rebuild the scene-disjoint baseline splits from the 2,420-question cohort.

Questions from scenes whose name starts with one of TEST_PREFIXES form the test split (758 questions, 14 scenes); the
remaining 37 scenes form the training pool (1,662 questions). The validation split takes, for every task, the 5
training-pool questions with the smallest sha256("<seed>\\n<question key>"), so it is part of the training pool.
val_84 is val_85 without one rigid_containment question.
No answers or verdicts are read.

usage: build_split.py [--cohort cohort_2420.jsonl] [--output-dir DIR] [--check]
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST_PREFIXES = ("Pomaria", "office_cubicles", "Wainscott", "school_")
VAL_PER_TASK = 5
VAL_84_DROPPED = ("Physical Structure/Rigid Containment/hall_conference_large/conference_hall_0/"
                  "hall_conference_large_scene_dict_storage2_2_revised__criterion_1.json",)


def question_key(metadata):
    key = str(metadata).replace("\\", "/").split("/json_clean/")[-1]
    parts = Path(key).parts
    if len(parts) < 5 or ".." in parts or Path(key).is_absolute():
        raise ValueError("Not a dataset-relative question path: " + key)
    return key


def is_test_scene(scene):
    return scene.startswith(TEST_PREFIXES)


def split_rows(rows, val_per_task=VAL_PER_TASK, seed=42):
    """(train, test, val) lists of manifest rows; train and test sorted by question key."""
    by_key = {}
    for row in rows:
        key = question_key(row["metadata"])
        if key in by_key:
            raise ValueError("Duplicate question: " + key)
        by_key[key] = row
    train, test = [], []
    for key, row in sorted(by_key.items()):
        (test if is_test_scene(Path(key).parts[2]) else train).append(row)
    by_task = defaultdict(list)
    for row in train:
        by_task[row["task"]].append(row)
    val = []
    for task, task_rows in sorted(by_task.items()):
        if len(task_rows) < val_per_task:
            raise ValueError("Too few training questions for validation: " + task)
        ranked = sorted(task_rows, key=lambda r: hashlib.sha256(
            (str(seed) + "\n" + question_key(r["metadata"])).encode()).hexdigest())
        val.extend(ranked[:val_per_task])
    return train, test, val


def to_jsonl(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, default=HERE / "cohort_2420.jsonl")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="compare with the files in --output-dir instead of writing")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.cohort.read_text().splitlines() if line.strip()]
    train, test, val = split_rows(rows, seed=args.seed)
    if (len(train), len(test), len(val)) != (1662, 758, 85):
        raise ValueError("Unexpected split sizes: " + repr((len(train), len(test), len(val))))
    val_84 = [r for r in val if question_key(r["metadata"]) not in VAL_84_DROPPED]
    splits = {"train_1662": train, "test_758": test, "val_85": val, "val_84": val_84}
    ok = True
    for name, subset in splits.items():
        path = args.output_dir / (name + ".jsonl")
        if args.check:
            same = path.exists() and path.read_text() == to_jsonl(subset)
            ok &= same
            print("{}: {}".format(path.name, "identical" if same else "DIFFERENT"))
        else:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(to_jsonl(subset))
    scenes = [{Path(question_key(r["metadata"])).parts[2] for r in subset} for subset in (train, test)]
    print("questions: train {} (including val), test {}, val {}, val_84 {}".format(
        len(train), len(test), len(val), len(val_84)))
    print("scenes: train {}, test {}, overlap {}".format(len(scenes[0]), len(scenes[1]), len(scenes[0] & scenes[1])))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
