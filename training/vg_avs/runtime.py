"""Simulator and reader adapters built on the actor's selector runtime.

Imports are lazy: data builders and unit tests do not initialize OmniGibson.
The replay factory keeps one episode loaded while visiting its states in order.
Rendering must run inside the simulator image; scoring needs only the
OpenAI-compatible reader endpoint (OPENAI_BASE_URL).
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import random
import sys

from common import ACTOR_ROOT, resolve


def actor_runtime():
    actor_path = ACTOR_ROOT / "src/active_explore"
    if not (actor_path / "selector_runtime.py").is_file():
        raise RuntimeError("selector_runtime.py not found; set ESI_VGAVS_ACTOR_ROOT to the actor root")
    if str(actor_path) not in sys.path:
        sys.path.insert(0, str(actor_path))
    return importlib.import_module("selector_runtime")


def reader_factory():
    return actor_runtime().ReaderClient(api_key=os.environ.get("ESI_READER_API_KEY"))


class ReplayFactory:
    """Rebuild the task and replay the episode's action prefix before previews.

    Episodes store no physics snapshots, so physical interactions are replayed,
    not restored bit for bit.
    """
    def __init__(self):
        self.pipeline = None
        self.env = None
        self.episode = None
        self.prefix = []

    def close(self):
        if self.env is not None:
            try:
                self.pipeline.task_cleanup_runtime(self.task, self.env, self.payload, self.task_state)
            finally:
                self.pipeline._SEG_BRIDGE["sensor"] = None
                self.pipeline.og.clear()
                self.env = None
                self.episode = None

    def _load(self, state, work_dir):
        self.close()
        shared = actor_runtime()
        p = importlib.import_module("pipeline")
        self.pipeline = p
        path = ACTOR_ROOT / "dataset/json_clean" / state["question_key"]
        self.payload = p.load_question_json(path)
        self.task = p.load_task_module_for_payload(state["task"], self.payload)
        seed = int(self.payload.get("seed", 42))
        random.seed(seed)
        p.np.random.seed(seed)
        p.th.manual_seed(seed)
        self.task_state = p.task_preprocess(self.task, self.payload, path, None)
        if self.task_state.get("skip_reason"):
            raise ValueError(self.task_state["skip_reason"])
        _, _, self.camera_info = self.task.initial_camera(self.payload)
        # Use the episode's camera context, including postprocess selection and
        # stacking object ordering.
        saved_answer = json.loads(resolve(state["answer_file"]).read_text())
        self.camera_info.update(saved_answer.get("camera_info", {}))
        scene, room = self.task.scene_room(self.payload)
        config = p.task_build_env_config(self.task, scene, room,
                                         os.environ.get("ESI_VGAVS_ROBOT", "Fetch"),
                                         self.task.build_env_objects(self.payload),
                                         full_scene=bool(getattr(self.task, "FULL_SCENE", False)), payload=self.payload)
        seg = (os.environ.get("ESI_VIEWER_SEG", "auto") != "0"
               and getattr(self.task, "NEEDS_VIEWER_SEG", False)
               and not getattr(self.task, "DISABLE_VIEWER_CAMERA_MODALITIES", False))
        if seg:
            render = config.get("render", {}) or {}
            config.setdefault("env", {})["external_sensors"] = [{
                "sensor_type": "VisionSensor", "name": "esi_seg_cam",
                "modalities": ["rgb", "seg_semantic", "seg_instance", "seg_instance_id"],
                "sensor_kwargs": {"image_height": render.get("viewer_height", 720),
                                  "image_width": render.get("viewer_width", 1280)},
                "position": [0., 0., 2.], "orientation": [0., 0., 0., 1.], "include_in_obs": False,
            }]
        self.env = p.og.Environment(configs=config)
        p._SEG_BRIDGE["sensor"] = None
        if seg:
            sensors = getattr(self.env, "external_sensors", None) or getattr(self.env, "_external_sensors", {})
            sensor = sensors["esi_seg_cam"]
            for key in ("seg_semantic", "seg_instance", "seg_instance_id"):
                if key in sensor._annotators:
                    p.og.sim._viewer_camera._annotators[key] = sensor._annotators[key]
            p._SEG_BRIDGE["sensor"] = sensor
        for _ in range(p.task_initial_settle_steps(self.task)):
            p.og.sim.step()
        p.task_postprocess_env(self.task, self.env, self.payload, self.camera_info, self.task_state)
        self.sim = shared.SimHandle(p, self.task, self.env, self.payload, self.camera_info, self.task_state)
        self.episode = state["episode_dir"]
        self.prefix = []

    @contextmanager
    def __call__(self, state, work_dir):
        work_dir = Path(work_dir)
        wanted = state["prefix"]
        if self.episode != state["episode_dir"] or wanted[:len(self.prefix)] != self.prefix:
            self._load(state, work_dir)
        p = self.pipeline
        for entry in wanted[len(self.prefix):]:
            pos = p.np.asarray(entry["camera"]["position"], dtype=float)
            quat = p.np.asarray(entry["camera"]["quaternion_xyzw"], dtype=float)
            # Capture hooks can set task state; preserve their place before
            # dispatch even though only candidate images are scored.
            p.task_capture_image(self.task, self.env, self.payload, self.camera_info, pos, quat,
                                 work_dir / "replay_{:03d}.png".format(entry["step"]), self.task_state)
            _, _, result = p.execute_action(self.task, self.env, self.payload, self.camera_info,
                                            pos, quat, entry["action"], task_state=self.task_state,
                                            step=entry["step"], step_image_dir=work_dir)
            if not result.get("handled"):
                raise ValueError("Replay could not dispatch: " + entry["action"])
        self.prefix = list(wanted)
        pos = p.np.asarray(state["camera"]["position"], dtype=float)
        quat = p.np.asarray(state["camera"]["quaternion_xyzw"], dtype=float)
        p.task_capture_image(self.task, self.env, self.payload, self.camera_info, pos, quat,
                             work_dir / "restored_query.png", self.task_state)
        p.set_camera(pos, quat)
        self.sim.step = state["step"]
        yield self.sim


sim_factory = ReplayFactory()
