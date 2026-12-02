#!/usr/bin/env python3
"""Render the phase reference images of the unobserved_change questions.

An unobserved_change question shows the model one view of every hidden box before (image1) and
after (image2) the change. The ESI-Bench release contains the question files but not these
images, so they are rendered here: each question's stored containers and phase contents are
re-spawned with ESI-Bench's own generation code (src/dataset_generation of the --esi-root
checkout), the boxes are opened, and every stored reference camera pose is rendered in its
phase.

Output, the layout the actor reads from ESI_UC_REFERENCE_ROOT:
  <out-root>/<scene>__<room>__<id>/image1/<file>.png
  <out-root>/<scene>__<room>__<id>/image2/<file>.png
  <out-root>/<scene>__<room>__<id>/manifest.json    the rendered files; marks the question as finished

Rows of other tasks in the manifest are ignored and finished questions are skipped. After
--max-scene-loads fresh scene loads the process exits with code 3; run it again until it exits
with 0 (all rendered) or 1 (some questions failed):

  until python tools/render_uc_references.py --esi-root /workspace/ESI-Bench \\
      --manifest manifests/cohort_2420.jsonl --out-root /outputs/uc_references; \\
      [ $? -ne 3 ]; do :; done

Runs inside the simulator image and needs a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ACTOR_DIR = Path(__file__).resolve().parents[1] / 'src' / 'active_explore'
TASK = 'unobserved_change'
# Generation modules, simulator and torch; bound in main() once --esi-root is on sys.path.
bcm = buc = og = th = None


def _load_question(path: str) -> dict:
    with open(path) as f:
        d = json.load(f)
    for key in ("metadata_json", "gt_camera_poses", "options_json", "image_paths_json"):
        if isinstance(d.get(key), str):
            try:
                d[key] = json.loads(d[key])
            except Exception:
                pass
    return d


def _room_context(env, scene_name: str, room_name: str, floor_name: str | None) -> dict:
    """Recompute the room-scan inputs the generation code derived at runtime.

    All of these are deterministic functions of the loaded scene.
    """
    scene = env.scene
    wall_records = bcm._collect_wall_records(scene)
    structural_wall_bboxes = [w.bbox_world_xy for w in wall_records if w.is_structural_wall]
    room_objects = bcm._collect_room_objects(scene, room_name)
    if not room_objects:
        raise ValueError(f"No objects found in room '{room_name}'.")
    room_bbox_info = bcm._resolve_room_bbox(scene, room_name, structural_wall_bboxes)
    room_bbox_xyxy = room_bbox_info.get("expanded_bbox_world_xy")
    floors = [o for o in room_objects if o.category == "floors"]
    if not floors:
        raise ValueError(f"No floor object found in room '{room_name}'.")
    provisional = None
    if floor_name:
        provisional = next((f for f in floors if f.name == floor_name), None)
    if provisional is None:
        provisional = max(floors, key=lambda f: f.footprint_area)
    # Placements are taken from the question, so this position only has to lie in the room.
    agent_pos = None
    if room_bbox_xyxy is not None:
        agent_pos = [
            0.5 * (float(room_bbox_xyxy[0]) + float(room_bbox_xyxy[2])),
            0.5 * (float(room_bbox_xyxy[1]) + float(room_bbox_xyxy[3])),
            float(provisional.bbox_max[2]),
        ]
    floor_record = bcm._select_floor(room_objects, provisional.name, agent_pos)
    blockers = [o for o in room_objects if bcm._is_floor_blocker(o, floor_record.bbox_max[2])]
    return {
        "scene": scene,
        "room_objects": room_objects,
        "floor_record": floor_record,
        "blockers": blockers,
        "room_bbox_xyxy": room_bbox_xyxy,
        "room_bbox_info": room_bbox_info,
        "agent_pos": agent_pos,
    }


def _set_viewer_pose(position, quaternion_xyzw) -> None:
    og.sim._viewer_camera.set_position_orientation(
        th.tensor([float(v) for v in position], dtype=th.float32),
        th.tensor([float(v) for v in quaternion_xyzw], dtype=th.float32),
    )


def _render_pose_to_file(pose: dict, out_path: Path) -> None:
    cam = pose.get("camera_pose") or {}
    fov = pose.get("fov_deg")
    if fov:
        bcm._set_viewer_camera_fov(float(fov))
    _set_viewer_pose(cam["position"], cam["quaternion_xyzw"])
    _, _, image = bcm._get_viewer_frame()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bcm._save_rgb_png(str(out_path), image)


def _view_rel_path(pose: dict, idx: int) -> str:
    """Relative output path for a stored pose: the last two segments of its generation path."""
    for key in ("view_id", "original_image_path"):
        v = pose.get(key)
        if isinstance(v, str) and v.endswith(".png"):
            parts = [seg for seg in v.replace("\\", "/").split("/") if seg not in ("", ".", "..")]
            # Two segments (e.g. image1/image1_box_00.png) keep sibling phases apart.
            return "/".join(parts[-2:])
    state = pose.get("state_key") or "state"
    return f"gt_view/{state}_{idx:03d}.png"


def _uc_entries_from_boxes(boxes: list[dict]) -> list[dict]:
    entries = []
    for box in boxes:
        c = box.get("container") or {}
        entries.append(
            {
                "case": "hidden_in_box",
                "contains_ball": False,
                # bbox is also the placement fallback inside _prepare_hidden_in_box_entries.
                "container_object": {"bbox": c.get("bbox")},
                "container_state": {"open": False},
                "container_spec": {
                    "name": c.get("name"),
                    "category": c.get("category"),
                    "model": c.get("model"),
                    "color_label": c.get("color_label"),
                    "placement": c.get("placement"),
                    "orientation": [0.0, 0.0, 0.0, 1.0],
                    "size_class": "unknown",
                },
                "ball_positions": [],
            }
        )
    return entries


def _uc_states_from_boxes(boxes: list[dict]) -> list[dict]:
    def payload_to_content(payload: dict | None) -> dict | None:
        if not payload:
            return None
        # Generation stored the model under "model"; the spawner reads "representative_model".
        content = dict(payload)
        content.setdefault("representative_model", payload.get("model"))
        return content

    states = []
    for box in boxes:
        states.append(
            {
                "box_index": int(box.get("box_index", 0)),
                "position_label": str(box.get("position_label", f"box_{box.get('box_index', 0)}")),
                "change_type": box.get("change_type"),
                "phase1_content": payload_to_content(box.get("phase1_content")),
                "phase2_content": payload_to_content(box.get("phase2_content")),
            }
        )
    return states


def apply_unobserved_change(question: dict, env, ctx: dict, out_dir: Path) -> list[str]:
    """Replay both phases of the question, render each stored pose in its phase and return
    the rendered files relative to out_dir."""
    md = question["metadata_json"]
    qd = md["question_data"]
    boxes = qd.get("boxes") or []
    if not boxes:
        raise ValueError("unobserved_change question has no boxes in metadata")

    scene = ctx["scene"]
    scene_name = question["scene"]
    room_name = question["room"]
    task_type = str(md.get("task_type") or qd.get("task_type") or "change_detection")
    base_seed = int(md.get("seed", 7))
    q_idx = int(md.get("question_index", 0))
    question_seed = bcm._scoped_seed(base_seed, scene_name, room_name, task_type, q_idx)

    poses = question.get("gt_camera_poses") or []
    by_state: dict[str, list[dict]] = {}
    for pose in poses:
        by_state.setdefault(str(pose.get("state_key") or "image1"), []).append(pose)

    entries = _uc_entries_from_boxes(boxes)
    states = _uc_states_from_boxes(boxes)
    hidden_box_cache: dict[str, object] = {}
    views: list[str] = []
    phase_objects: list[object] = []
    try:
        bcm._prepare_hidden_in_box_entries(
            scene=scene,
            scene_name=scene_name,
            room_name=room_name,
            base_seed=base_seed,
            entries=entries,
            hidden_box_cache=hidden_box_cache,
            room_objects=ctx["room_objects"],
            floor_record=ctx["floor_record"],
            blockers=ctx["blockers"],
            room_bbox_xyxy=ctx["room_bbox_xyxy"],
            agent_pos=ctx["agent_pos"],
            timing_scope="uc_reference_replay",
        )
        live = [e for e in entries if (e.get("container_object") or {}).get("name")]
        if len(live) != len(boxes):
            raise RuntimeError(f"Expected {len(boxes)} containers, placed {len(live)}")

        for phase_key, state_key in (("phase1_content", "image1"), ("phase2_content", "image2")):
            phase_seed = bcm._scoped_seed(question_seed, phase_key.replace("_content", ""))
            placements, phase_objects = buc._spawn_content_for_phase(
                scene=scene,
                entries=entries,
                states=states,
                phase_key=phase_key,
                phase_seed=phase_seed,
            )
            tokens = bcm._open_all_closeup_containers(placements, hidden_in_box_only=True)
            try:
                bcm._step_sim(5)
                for idx, pose in enumerate(by_state.get(state_key, [])):
                    rel = _view_rel_path(pose, idx)
                    _render_pose_to_file(pose, out_dir / rel)
                    views.append(rel)
            finally:
                for token in reversed(tokens):
                    bcm._restore_container_after_closeup(token)
                buc._cleanup_scene_objects(scene, phase_objects)
                phase_objects = []
    finally:
        buc._cleanup_scene_objects(scene, phase_objects)
        buc._cleanup_scene_objects(scene, list(hidden_box_cache.values()))
        try:
            bcm._set_viewer_camera_fov()
        except Exception:
            pass
    return views


def render(paths: list[str], out_root: Path, max_loads: int) -> None:
    env = None
    env_key = None
    fresh_loads = ok = fail = 0
    total = len(paths)
    for i, qpath in enumerate(paths, 1):
        try:
            question = _load_question(qpath)
        except Exception as exc:
            print(f"[uc-refs {i}/{total}] FAIL load {exc} :: {qpath}", flush=True)
            fail += 1
            continue
        uid = f"{question['scene']}__{question['room']}__{question['id']}"
        out_dir = out_root / uid
        manifest_path = out_dir / "manifest.json"
        if manifest_path.exists():
            ok += 1
            continue
        md = question.get("metadata_json") or {}
        scene_name = question["scene"]
        room_name = question["room"]
        try:
            config = bcm._build_config(
                scene_name=scene_name, robot="R1", load_full_scene=False, room_names=[room_name]
            )
            key = json.dumps(config, sort_keys=True, default=str)
            if env is None or key != env_key:
                if env is not None:
                    og.clear()
                    env = None
                    env_key = None
                if fresh_loads >= max_loads:
                    print(f"[uc-refs] {max_loads} scene loads done; exiting with code 3, run again to continue",
                          flush=True)
                    os._exit(3)
                env = og.Environment(configs=config)
                env_key = key
                fresh_loads += 1
                bcm._set_viewer_camera_fov()
            ctx = _room_context(env, scene_name, room_name, md.get("floor_name"))
            views = apply_unobserved_change(question, env, ctx, out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps({"question": qpath, "views": views}, indent=1))
            ok += 1
            print(f"[uc-refs {i}/{total}] OK views={len(views)} :: {qpath}", flush=True)
        except Exception as exc:
            fail += 1
            traceback.print_exc()
            print(f"[uc-refs {i}/{total}] FAIL {exc.__class__.__name__}: {exc} :: {qpath}", flush=True)
            # A failed replay can leave objects behind; the next question loads the scene fresh.
            try:
                og.clear()
            except Exception:
                pass
            env = None
            env_key = None
    print(f"[uc-refs] done ok={ok} fail={fail}", flush=True)
    sys.stdout.flush()
    # os._exit keeps the exit code; og.shutdown() ends the process with code 0.
    if fail:
        os._exit(1)
    og.shutdown()


def main() -> None:
    global bcm, buc, og, th
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--esi-root", type=Path, required=True, help="ESI-Bench checkout (dataset and generation code)")
    parser.add_argument("--manifest", type=Path, required=True, help='JSONL of {"task", "metadata"} rows')
    parser.add_argument("--out-root", type=Path, required=True, help="output root, used as ESI_UC_REFERENCE_ROOT")
    parser.add_argument("--max-scene-loads", type=int, default=3, help="fresh scene loads per process (default 3)")
    args = parser.parse_args()
    esi_root = args.esi_root.resolve()
    paths = []
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("task") == TASK:
            paths.append(str(esi_root / row["metadata"]))  # an absolute metadata path is kept by the join

    # Import order: the generation modules, then the actor's pipeline (which applies the
    # actor's simulator settings), then torch.
    generation = esi_root / "src" / "dataset_generation"
    for path in (generation / "task_counting", generation / "task_unobserved_changes", ACTOR_DIR):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import batch_counting_merge as bcm
    import batch_unobserved_changes as buc
    import pipeline  # noqa: F401
    import torch as th

    og = bcm.og
    render(paths, args.out_root.resolve(), args.max_scene_loads)


if __name__ == "__main__":
    main()
