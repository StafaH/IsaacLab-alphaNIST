# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visual policy encoders, fusion and recurrent models for AlphaNIST."""

from __future__ import annotations

from contextlib import nullcontext
import math

import torch
from isaaceye.learning.fusion import FusionLayer
from rsl_rl.models import RNNModel
from rsl_rl.modules import RNN, HiddenState
from tensordict import TensorDict
from torch import nn

from isaaclab_tasks.contrib.nist.config.agents.models import SimBaNetwork


class VisionFusion(nn.Module):
    """Fovi language/vision fusion with text tokens removed.

    CLS attends to every token; spatial queries attend to CLS. A shared spatial
    projection preserves token order before concatenation with the learned CLS.
    """

    def __init__(
        self,
        vision_dim: int,
        vision_tokens: int,
        width: int = 256,
        heads: int = 4,
        blocks: int = 2,
        spatial_channels: int = 4,
        output_dim: int = 128,
    ) -> None:
        super().__init__()
        if min(vision_dim, vision_tokens, width, heads, blocks, spatial_channels, output_dim) <= 0 or width % heads:
            raise ValueError("Fusion dimensions must be positive and width divisible by heads.")
        self.vision_tokens = vision_tokens
        self.vision_projection = nn.Linear(vision_dim, width)
        self.position_embedding = nn.Parameter(torch.empty(vision_tokens, width))
        nn.init.normal_(self.position_embedding)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.ModuleList(FusionLayer(width, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        allowed = torch.ones(1 + vision_tokens, 1 + vision_tokens, dtype=torch.bool)
        allowed[1:, 1:] = False
        self.register_buffer("allowed", allowed)
        self.spatial_projection = nn.Linear(width, spatial_channels)
        self.readout = nn.Sequential(nn.Linear(width + vision_tokens * spatial_channels, output_dim), nn.GELU())

    def forward(self, vision: torch.Tensor) -> torch.Tensor:
        """Fuse spatial tokens with shape (batch, patches, channels)."""
        visual = self.vision_projection(vision.float()) + self.position_embedding
        tokens = torch.cat((self.cls.expand(len(vision), -1, -1), visual), dim=1)
        for block in self.blocks:
            tokens = block(tokens, self.allowed[None, None])
        tokens = self.norm(tokens)
        spatial = self.spatial_projection(tokens[:, 1:]).flatten(1)
        return self.readout(torch.cat((tokens[:, 0], spatial), dim=-1))


class VisualRecurrentModel(RNNModel):
    """Frozen DINO tokens, trainable fusion, GRU memory and a SimBa action head.

    Only proprioception is empirically normalized. Privileged state and task
    identity cannot enter this actor. RSL-RL owns rollout and episode memory.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        *,
        fusion_dim: int = 128,
        fusion_width: int = 256,
        fusion_heads: int = 4,
        fusion_blocks: int = 2,
        spatial_channels: int = 4,
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 1,
        simba_blocks: int = 2,
        expansion_factor: int = 4,
        obs_normalization: bool = True,
        use_mixed_precision: bool = False,
        distribution_cfg: dict | None = None,
    ) -> None:
        if rnn_type not in ("gru", "lstm"):
            raise ValueError("rnn_type must be gru or lstm.")
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
            rnn_type=rnn_type,
            rnn_hidden_dim=rnn_hidden_dim,
            rnn_num_layers=rnn_num_layers,
        )
        self.fusion = VisionFusion(
            obs["vision"].shape[-1],
            obs["vision"].shape[-2],
            fusion_width,
            fusion_heads,
            fusion_blocks,
            spatial_channels,
            fusion_dim,
        )
        self.rnn = RNN(self.obs_dim + fusion_dim, rnn_hidden_dim, rnn_num_layers, rnn_type)
        self.use_mixed_precision = use_mixed_precision
        self.output_dim = output_dim
        head_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = SimBaNetwork(rnn_hidden_dim, head_dim, rnn_hidden_dim, simba_blocks, expansion_factor, "swish")
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)

    @property
    def output_std(self) -> torch.Tensor:
        """Report zero exploration noise for the deterministic DAgger logger."""
        if self.distribution is None:
            return self.fusion.cls.new_zeros(self.output_dim)
        return self.distribution.std

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        if set(obs_groups[obs_set]) != {"proprio", "vision"}:
            raise ValueError("The visual actor accepts only proprio and vision observations.")
        if obs["vision"].ndim != 3 or obs["proprio"].ndim != 2:
            raise ValueError("Expected spatial vision tokens and current, unstacked proprioception.")
        return ["proprio"], obs["proprio"].shape[-1]

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Support both online DAgger steps and padded recurrent PPO sequences."""
        vision = obs["vision"]
        proprio = obs["proprio"]
        if masks is not None:
            # Fuse real frames only; reset-dependent trajectory padding can
            # otherwise multiply the visual activations in a PPO minibatch.
            vision = vision[masks]
            proprio = proprio[masks]
        mixed_precision = self.use_mixed_precision and vision.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16) if mixed_precision else nullcontext():
            visual = self.fusion(vision.reshape(-1, *vision.shape[-2:]))
            visual = visual.reshape(*vision.shape[:-2], -1)
            proprio = self.obs_normalizer(proprio)
            latent = torch.cat((proprio, visual), dim=-1)
            if masks is not None:
                padded_latent = latent.new_zeros(*masks.shape, latent.shape[-1])
                padded_latent[masks] = latent
                latent = padded_latent
            result = self.rnn(latent, masks, hidden_state)
            result = result if masks is not None else result.squeeze(0)
        # The parent forward builds the action head and distribution outside autocast.
        return result.float() if mixed_precision else result

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("Use the NIST visual playback script to include fusion and DINO preprocessing.")

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        raise NotImplementedError("Use the NIST visual playback script to include fusion and DINO preprocessing.")


class SpatialSoftmax2d(nn.Module):
    """Spatial pooling retaining the depth checkpoint's parameter and buffer layout."""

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
        temperature = self.log_temperature.exp().clamp_min(1.0e-3).reshape(1, -1, 1)
        weights = (features.flatten(start_dim=2) / temperature).softmax(dim=-1)
        positions = torch.cat((self.pos_x.reshape(1, -1), self.pos_y.reshape(1, -1))).T
        return (weights @ positions).transpose(1, 2).reshape(features.shape[0], -1)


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
