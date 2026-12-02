"""Camera arithmetic of pipeline.apply_camera_action (0.25 m, 15 degrees) without OmniGibson."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

from common import CAMERA_ACTIONS


def valid_pose(value):
    if not isinstance(value, dict):
        return None
    pos, quat = value.get("position"), value.get("quaternion_xyzw")
    if not isinstance(pos, (list, tuple)) or not isinstance(quat, (list, tuple)):
        return None
    if len(pos) != 3 or len(quat) != 4:
        return None
    values = list(pos) + list(quat)
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in values):
        return None
    if abs(sum(x * x for x in quat) - 1) > 0.02:
        return None
    return {"position": list(pos), "quaternion_xyzw": list(quat)}


def primitive_pose(pose, action):
    if valid_pose(pose) is None or action not in CAMERA_ACTIONS:
        raise ValueError("Invalid pose or camera primitive")
    pos = np.asarray(pose["position"], dtype=float).copy()
    rotation = Rotation.from_quat(pose["quaternion_xyzw"])
    right = rotation.apply([1., 0., 0.])
    forward = np.cross([0., 0., 1.], right)

    def flat(vector):
        vector = np.array(vector, dtype=float)
        vector[2] = 0
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 1e-9 else vector

    translations = {"move_forward": forward, "move_backward": -forward,
                    "move_left": -right, "move_right": right}
    if action in translations:
        pos += 0.25 * flat(translations[action])
    elif action == "move_up":
        pos[2] += 0.25
    elif action == "move_down":
        pos[2] = max(0.01, pos[2] - 0.25)
    elif action in ("turn_left", "turn_right"):
        sign = 1 if action == "turn_left" else -1
        rotation = Rotation.from_rotvec([0, 0, sign * math.radians(15)]) * rotation
    else:
        sign = 1 if action == "turn_up" else -1
        rotation = Rotation.from_rotvec(right * sign * math.radians(15)) * rotation
    return {"position": pos.tolist(), "quaternion_xyzw": rotation.as_quat().tolist()}


def yaw_pitch(pose):
    rotation = Rotation.from_quat(pose["quaternion_xyzw"])
    # OmniGibson's optical direction is local -Z (not the horizontal
    # translation direction). Local +X supplies yaw even for a vertical view.
    forward = rotation.apply([0., 0., -1.])
    right = rotation.apply([1., 0., 0.])
    yaw = math.atan2(right[1], right[0])
    pitch = math.atan2(forward[2], math.hypot(forward[0], forward[1]))
    return yaw, pitch


def pose_distance(a, b, yaw_weight=0.25, pitch_weight=0.25):
    ay, ap = yaw_pitch(a)
    by, bp = yaw_pitch(b)
    yaw = abs(math.atan2(math.sin(ay - by), math.cos(ay - by)))
    return float(np.linalg.norm(np.asarray(a["position"]) - b["position"])) + yaw_weight * yaw + pitch_weight * abs(ap - bp)


def camera_label(pose, targets, yaw_weight=0.25, pitch_weight=0.25):
    if not targets or min(yaw_weight, pitch_weight) < 0:
        raise ValueError("Targets and nonnegative angle weights are required")
    distances = [pose_distance(pose, t["camera_pose"], yaw_weight, pitch_weight) for t in targets]
    nearest = min(range(len(targets)), key=distances.__getitem__)
    target = targets[nearest]
    costs = [pose_distance(primitive_pose(pose, a), target["camera_pose"], yaw_weight, pitch_weight) for a in CAMERA_ACTIONS]
    best = min(range(len(costs)), key=costs.__getitem__)
    gain = distances[nearest] - costs[best]
    return {"label": CAMERA_ACTIONS[best], "pose_gain": gain,
            "distance_before": distances[nearest], "distance_after": costs[best], "target": target}
