# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-channel wrist-depth observations for Factory policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def preprocess_factory_depth(depth: torch.Tensor, near: float = 0.05, far: float = 2.0) -> torch.Tensor:
    """Normalize camera-plane depth in meters, replacing invalid pixels with zero.

    Args:
        depth: Camera image with shape ``[N, H, W, 1]``.
        near: Nearest accepted depth in meters, inclusive.
        far: Farthest accepted depth in meters, inclusive; also the normalization scale.

    Returns:
        One depth channel with the original shape, dtype and device. No validity channel is appended.
    """
    if depth.ndim != 4 or depth.shape[-1] != 1:
        raise ValueError(f"Expected depth with shape [N, H, W, 1], received {tuple(depth.shape)}.")
    if not 0.0 < near < far < float("inf"):
        raise ValueError("Depth limits must satisfy 0 < near < far < infinity.")
    valid = torch.isfinite(depth) & (depth >= near) & (depth <= far)
    return torch.where(valid, depth / far, 0.0)


def factory_depth_image(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, near: float = 0.05, far: float = 2.0
) -> torch.Tensor:
    """Read one camera's depth and return normalized ``[N, H, W, 1]`` images."""
    depth = env.scene.sensors[sensor_cfg.name].data.output["depth"]
    if not isinstance(depth, torch.Tensor):
        depth = depth.torch
    return preprocess_factory_depth(depth, near=near, far=far)
