"""Small, CPU-only IO helpers shared by the VG-AVS preparation tools.

ESI_ROOT is the directory against which relative paths stored in the data files
(images, episode directories, answer files) are resolved. It defaults to the
release root. ESI_VGAVS_ACTOR_ROOT is the actor checkout that provides
src/active_explore and dataset/json_clean; it also defaults to the release root,
so the policy prompt is always the one the evaluated selector sends.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


RELEASE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("ESI_ROOT", RELEASE_ROOT))
ACTOR_ROOT = Path(os.environ.get("ESI_VGAVS_ACTOR_ROOT", RELEASE_ROOT))

# Scene families held out for the Table 1 test split; never used for fitting
# or checkpoint selection.
TEST_PREFIXES = ("Pomaria", "office_cubicles", "Wainscott", "school_")


def load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def question_key(metadata):
    """Dataset-relative question path, e.g. '<category>/<task>/<scene>/<room>/q_000.json'."""
    key = str(metadata).replace("\\", "/").split("/json_clean/")[-1]
    parts = Path(key).parts
    if len(parts) < 5 or ".." in parts or Path(key).is_absolute():
        raise ValueError("Not a dataset-relative question path: " + key)
    return key


def is_test_scene(scene):
    return scene.startswith(TEST_PREFIXES)


# The policy prompt, parser and request body are imported from the evaluated
# selector so that training and serving cannot drift apart.
policy = load_file_module("vg_avs_policy", ACTOR_ROOT / "src/active_explore/selectors/vg_avs.py")
CAMERA_ACTIONS = policy.CAMERA_ACTIONS


def read_jsonl(path):
    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError("{}:{}: invalid JSON".format(path, number)) from exc


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def digest(value):
    """Hex sha256 of the canonical JSON of value, used as a deterministic id."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def relative(path, root=ROOT):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(root.resolve()))
    except ValueError:
        return str(path)


def resolve(path, root=ROOT):
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def decode(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def native_modules(actor_root=ACTOR_ROOT):
    # These modules are CPU-only. Never import pipeline or simulator-backed
    # task modules during offline preparation.
    path = str(Path(actor_root) / "src/active_explore")
    if path not in sys.path:
        sys.path.insert(0, path)
    from native_action_domain import public_action_domain
    from common_controls import answer_domain
    return public_action_domain, answer_domain


def validate_states(rows, expected_split):
    ids = set()
    for row in rows:
        key = question_key(row["question_key"])
        if is_test_scene(Path(key).parts[2]) or row.get("split") != expected_split:
            raise ValueError("Wrong split or held-out test scene: " + key)
        if row["state_id"] in ids:
            raise ValueError("Duplicate state_id: " + row["state_id"])
        ids.add(row["state_id"])
    return rows


def require_disjoint(train, val):
    overlap = {r["question_key"] for r in train} & {r["question_key"] for r in val}
    if overlap:
        raise ValueError("Training/validation question leakage: " + repr(sorted(overlap)[:3]))
