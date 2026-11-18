# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Portable camera extrinsics and electronic fixation for AlphaNIST."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.utils.math import matrix_from_quat

from ..mdp.vision import goal_position_w

_CV_TO_GL = Rotation.from_rotvec([np.pi, 0, 0])


def opengl_to_viser(quaternion_xyzw: np.ndarray) -> np.ndarray:
    """Convert an OpenGL XYZW camera orientation to Viser's OpenCV WXYZ."""
    xyzw = (Rotation.from_quat(quaternion_xyzw) * _CV_TO_GL).as_quat()
    return xyzw[[3, 0, 1, 2]]


def viser_to_opengl(quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Convert a Viser OpenCV WXYZ camera orientation to OpenGL XYZW."""
    return (Rotation.from_quat(np.asarray(quaternion_wxyz)[[1, 2, 3, 0]]) * _CV_TO_GL.inv()).as_quat()


def look_at_opengl(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Aim an OpenGL camera at a world target, using Z-up except at the poles."""
    back = np.asarray(position) - np.asarray(target)
    length = np.linalg.norm(back)
    if length < 1e-6:
        raise ValueError("Move the camera away from the target before aiming it.")
    back /= length
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, back)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.stack((right, np.cross(back, right), back), axis=1)).as_quat()


def pose_document(position, quaternion_xyzw) -> dict:
    """Build a portable camera offset with position [m] and OpenGL orientation."""
    position = np.asarray(position, dtype=float)
    quaternion = np.array(quaternion_xyzw, dtype=float, copy=True)
    if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(np.r_[position, quaternion]).all():
        raise ValueError("Camera pose must contain finite XYZ and XYZW values.")
    if np.linalg.norm(quaternion) < 1e-8:
        raise ValueError("Camera quaternion must be nonzero.")
    quaternion /= np.linalg.norm(quaternion)
    return {
        "position": position.tolist(),
        "quaternion_xyzw": quaternion.tolist(),
        "convention": "opengl",
    }


def load_pose(path: Path) -> dict:
    """Read and validate a saved camera offset."""
    data = json.loads(path.read_text())
    if data.get("convention") != "opengl":
        raise ValueError("Saved camera orientation must use the OpenGL convention.")
    return {**data, **pose_document(data["position"], data["quaternion_xyzw"])}


def apply_mount_pose(env, position, quaternion_xyzw, track_goal: bool, *, eye=None, render=True) -> None:
    """Move the physical mount and refresh the base used for electronic fixation."""
    eye = env.scene["eye"] if eye is None else eye
    pose = pose_document(position, quaternion_xyzw)
    eye.cfg.offset.pos = tuple(pose["position"])
    eye.cfg.offset.rot = tuple(pose["quaternion_xyzw"])
    positions = env.scene.env_origins + torch.tensor(pose["position"], device=env.device)
    orientations = torch.tensor(pose["quaternion_xyzw"], device=env.device).expand(env.num_envs, -1)
    eye.set_world_poses(positions, orientations, convention="opengl")
    # IsaacEye caches the physical mount at initialization. Refresh that cache
    # after placement edits so fixation composes with the edited mount, not the old one.
    _, local_orientation = eye._view.get_local_poses()
    eye._calibrated_base_local_orientation = matrix_from_quat(local_orientation.torch).clone()
    angles = torch.zeros((env.num_envs, 2), device=env.device)
    if track_goal:
        from isaaclab.utils.math import quat_apply_inverse

        direction = quat_apply_inverse(orientations, goal_position_w(env) - positions)
        x, y, z = (direction * direction.new_tensor((1, -1, -1))).unbind(-1)
        angles = torch.stack((-torch.atan2(y, torch.sqrt(x.square() + z.square())), -torch.atan2(x, z)), -1)
    eye.set_calibrated_angles(angles)
    if render:
        eye.update(0.0, force_recompute=True)


def foveation_cmf(strength: float, default_cmf: float = 0.0075) -> float:
    """Map preview strength to CMF: zero is uniform, one is the task default."""
    if not math.isfinite(strength) or not 0 <= strength <= 2:
        raise ValueError("Foveation strength must be between 0 and 2.")
    # A finite uniform limit keeps the existing analytic LUT inverse valid.
    # Its deviation from uniform angular sampling is within float32 rounding.
    if strength == 0:
        return 1e8
    return 0.5 / math.expm1(strength * math.log1p(0.5 / default_cmf))
