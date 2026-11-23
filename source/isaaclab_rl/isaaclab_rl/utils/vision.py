# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tensor operations shared by visual policies."""

import torch


def spatial_softmax(
    features: torch.Tensor, pos_x: torch.Tensor, pos_y: torch.Tensor, log_temperature: torch.Tensor
) -> torch.Tensor:
    """Reduce ``[N, C, H, W]`` features to expected x coordinates followed by y coordinates.

    The caller owns the coordinate grid and learned per-channel log temperature. A single
    matrix multiplication avoids materializing two full-sized weighted feature maps.
    """
    temperature = log_temperature.exp().clamp_min(1.0e-3).reshape(1, -1, 1)
    weights = (features.flatten(start_dim=2) / temperature).softmax(dim=-1)
    positions = torch.cat((pos_x.reshape(1, -1), pos_y.reshape(1, -1))).T
    return (weights @ positions).transpose(1, 2).reshape(features.shape[0], -1)
