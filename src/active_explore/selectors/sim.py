"""Reversible previews over pipeline functions; simulator imports stay lazy."""
from copy import deepcopy
from pathlib import Path
import random
import time

import numpy as np

from .base import Preview, SimHandle as SimInterface


def copy_state(value, torch):
    """Copy mutable task data while preserving live simulator object handles."""
    if isinstance(value, dict):
        return {key: copy_state(item, torch) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_state(item, torch) for item in value]
    if isinstance(value, tuple):
        return tuple(copy_state(item, torch) for item in value)
    if isinstance(value, (set, np.ndarray, random.Random, np.random.Generator, np.random.RandomState)):
        return deepcopy(value)
    if torch.is_tensor(value):
        return value.clone()
    return value


class GraspSnapshot:
    """Native temporary grasp joints and visual_only are outside dump_state."""
    def __init__(self, pipeline, env, task_module, task_state):
        self.pipeline, self.task_module = pipeline, task_module
        self.visual = [(obj, obj.visual_only) for obj in getattr(env.scene, "objects", [])
                       if hasattr(obj, "visual_only")]
        self.has_global = hasattr(task_module, "AG_JOINT_PRIM")
        self.global_joint = getattr(task_module, "AG_JOINT_PRIM", None)
        self.global_path = str(self.global_joint.GetPrimPath()) if self.global_joint is not None else None
        paths = {str(value) for key, value in task_state.items()
                 if key.endswith("joint_prim_path") and value}
        if self.global_path:
            paths.add(self.global_path)
        for robot in getattr(env, "robots", []):
            for link in getattr(robot, "eef_links", {}).values():
                paths.add(f"{link.prim_path}/ag_constraint")
        self.paths = sorted(paths)
        self.stage = getattr(pipeline.og.sim, "stage", None)
        if self.paths:
            from pxr import Sdf

            self.sdf = Sdf
            self.layer = self.stage.GetEditTarget().GetLayer()
            self.saved = Sdf.Layer.CreateAnonymous()
            for path in self.paths:
                if self.layer.GetPrimAtPath(path):
                    Sdf.CreatePrimInLayer(self.saved, str(Sdf.Path(path).GetParentPath()))
                    if not Sdf.CopySpec(self.layer, path, self.saved, path):
                        raise RuntimeError(f"Could not snapshot grasp joint: {path}")

    def restore(self):
        if self.paths:
            with self.pipeline.og.sim.editing_usd():
                for path in self.paths:
                    self.stage.RemovePrim(path)
                    if self.saved.GetPrimAtPath(path):
                        if not self.sdf.CopySpec(self.saved, path, self.layer, path):
                            raise RuntimeError(f"Could not restore grasp joint: {path}")
            self.pipeline.og.sim.update_handles()
        for obj, visual_only in self.visual:
            if obj.visual_only != visual_only:
                obj.visual_only = visual_only
        if self.has_global:
            self.task_module.AG_JOINT_PRIM = self.stage.GetPrimAtPath(self.global_path) if self.global_path else None


class SimHandle(SimInterface):
    def __init__(self, pipeline, task_module, env, payload, camera_info, task_state):
        self.pipeline, self.task_module, self.env = pipeline, task_module, env
        self.payload, self.camera_info, self.task_state = payload, camera_info, task_state
        self.step = 0

    def camera_pose(self):
        pos, quat = self.pipeline.og.sim._viewer_camera.get_position_orientation()
        return self.pipeline._as_numpy(pos).copy(), self.pipeline._as_numpy(quat).copy()

    def primitive_pose(self, pos, quat, action):
        if action not in self.pipeline.CAMERA_ACTIONS:
            raise ValueError(f"Not a camera primitive: {action}")
        return self.pipeline.apply_camera_action(np.array(pos, dtype=float), np.array(quat, dtype=float), action)

    def preview(self, action, out_path):
        p = self.pipeline
        started = time.monotonic()
        pos, quat = self.camera_pose()
        next_pos, next_quat = pos.copy(), quat.copy()
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rng = (random.getstate(), np.random.get_state(), p.th.get_rng_state().clone())
        cuda_rng = p.th.cuda.get_rng_state_all() if p.th.cuda.is_initialized() else None
        task_state = copy_state(self.task_state, p.th)
        camera_info = copy_state(self.camera_info, p.th)
        physical = action not in p.CAMERA_ACTIONS
        state = grasp = None
        ok = False
        try:
            if physical:
                state = deepcopy(p.og.sim.dump_state(serialized=False))
                grasp = GraspSnapshot(p, self.env, self.task_module, self.task_state)
                next_pos, next_quat, result = p.execute_action(
                    self.task_module, self.env, self.payload, self.camera_info, pos.copy(), quat.copy(), action,
                    task_state=self.task_state, step=self.step, step_image_dir=out_path.parent)
                ok = bool(result.get("handled") and result.get("success", True))
            else:
                next_pos, next_quat = self.primitive_pose(pos, quat, action)
                ok = True
            p.set_camera(next_pos, next_quat)
            p.capture_image(out_path)
        except Exception as exc:
            # A failed candidate gets an .error.txt and is not scored. Restoration failures
            # below propagate: continuing from a contaminated state is invalid.
            out_path.with_suffix(".error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
            ok = False
        finally:
            try:
                try:
                    if grasp is not None:
                        grasp.restore()
                finally:
                    if state is not None:
                        p.og.sim.load_state(state, serialized=False)
            finally:
                self.task_state.clear()
                self.task_state.update(task_state)
                self.camera_info.clear()
                self.camera_info.update(camera_info)
                try:
                    p.set_camera(pos, quat)
                finally:
                    random.setstate(rng[0])
                    np.random.set_state(rng[1])
                    p.th.set_rng_state(rng[2])
                    if cuda_rng is not None:
                        p.th.cuda.set_rng_state_all(cuda_rng)
        return Preview(action, out_path, next_pos.tolist(), next_quat.tolist(), ok, time.monotonic() - started)

    def capture_rgbd(self, out_dir):
        """Return RGB/depth paths, K and optical (+x right,+y down,+z forward) cam2world."""
        p = self.pipeline
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        camera = p.og.sim._viewer_camera
        camera.add_modality("depth_linear")
        # camera_parameters initializes its annotator lazily. Warm it before
        # rendering so RGB, depth, intrinsics and view matrix describe one pose.
        camera.camera_parameters
        rgb_path = p.capture_image(out_dir / "rgb.png")
        observations = camera.get_obs()[0]
        depth = p._as_numpy(observations["depth_linear"]).squeeze().astype(np.float32)
        depth_path = out_dir / "depth_linear.npy"
        np.save(depth_path, depth)
        intrinsics = p._as_numpy(camera.intrinsic_matrix).reshape(3, 3).copy()
        view = p._as_numpy(camera.camera_parameters["cameraViewTransform"]).reshape(4, 4).copy()
        # USD matrices use row vectors and a -Z-forward, +Y-up camera frame.
        cam2world = np.linalg.inv(view.T) @ np.diag([1.0, -1.0, -1.0, 1.0])
        return {"rgb": rgb_path, "rgb_path": rgb_path,
                "depth_linear": depth_path, "depth_path": depth_path,
                "intrinsics": intrinsics, "cam2world": cam2world, "cameraViewTransform": view}
