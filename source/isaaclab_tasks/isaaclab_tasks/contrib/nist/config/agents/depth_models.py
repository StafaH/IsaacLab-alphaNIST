# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spatial-softmax encoder for single-channel wrist depth."""

import math

import torch
from torch import nn


class SpatialSoftmax2d(nn.Module):
    """Reduce each feature map to its expected normalized image coordinates."""

    def __init__(self, num_channels: int, height: int, width: int) -> None:
        super().__init__()
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height) if height > 1 else torch.zeros(1),
            torch.linspace(-1.0, 1.0, width) if width > 1 else torch.zeros(1),
            indexing="ij",
        )
        self.register_buffer("pos_x", x.reshape(1, 1, -1), persistent=False)
        self.register_buffer("pos_y", y.reshape(1, 1, -1), persistent=False)
        self.log_temperature = nn.Parameter(torch.zeros(1, num_channels, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return ``[N, 2*C]`` coordinates from feature maps shaped ``[N, C, H, W]``."""
        weights = (features.flatten(start_dim=2) / self.log_temperature.exp().clamp_min(1.0e-3)).softmax(dim=-1)
        return torch.cat(((weights * self.pos_x).sum(dim=-1), (weights * self.pos_y).sum(dim=-1)), dim=-1)


class DepthEncoder(nn.Module):
    """Encode ``[N, H, W, 1]`` normalized depth without a validity-mask channel."""

    def __init__(self, input_shape: tuple[int, ...], output_dim: int = 128) -> None:
        super().__init__()
        if len(input_shape) != 3 or input_shape[-1] != 1 or min(input_shape) < 1:
            raise ValueError(f"DepthEncoder expects [H, W, 1], received {input_shape}.")
        self.output_dim = output_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            SpatialSoftmax2d(64, math.ceil(input_shape[0] / 8), math.ceil(input_shape[1] / 8)),
            nn.Linear(128, output_dim),
            nn.ELU(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.cnn(image.permute(0, 3, 1, 2).contiguous())
