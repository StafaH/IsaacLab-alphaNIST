# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Depth-image processing shared by simulated and recorded robot observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def preprocess_factory_depth(
    depth: torch.Tensor, near: float = 0.05, far: float = 2.0, output_size: tuple[int, int] | None = (128, 128)
) -> torch.Tensor:
    """Convert camera-plane depth into normalized depth and a valid-pixel mask.

    Args:
        depth: Camera-plane depth [m], shape [N, H, W, 1].
        near: Nearest accepted depth [m].
        far: Farthest accepted depth [m].
        output_size: Output image size [pixels] as (height, width), or ``None`` to preserve the input size.

    Returns:
        Depth divided by ``far`` and a validity mask, shape [N, H, W, 2]. Invalid depth is zero.
    """
    if depth.ndim != 4 or depth.shape[-1] != 1:
        raise ValueError(f"Expected depth with shape [N, H, W, 1], received {tuple(depth.shape)}.")
    if not 0.0 < near < far:
        raise ValueError("Depth limits must satisfy 0 < near < far.")
    valid = torch.isfinite(depth) & (depth >= near) & (depth <= far)
    normalized = torch.where(valid, depth / far, 0.0)
    image = torch.cat((normalized, valid.to(depth.dtype)), dim=-1)
    if output_size is not None and image.shape[1:3] != output_size:
        image = F.interpolate(image.permute(0, 3, 1, 2), size=output_size, mode="nearest").permute(0, 2, 3, 1)
    return image


def factory_depth_image(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, output_size: tuple[int, int] = (128, 128)
) -> torch.Tensor:
    """Read and preprocess a Factory depth camera for the student policy.

    Args:
        env: Factory environment containing the camera.
        sensor_cfg: Camera scene entity.
        output_size: Output image size [pixels] as (height, width).

    Returns:
        Normalized depth and validity mask, shape [N, H, W, 2].
    """
    depth = env.scene.sensors[sensor_cfg.name].data.output["depth"]
    if not isinstance(depth, torch.Tensor):
        depth = depth.torch
    return preprocess_factory_depth(depth, output_size=output_size)
