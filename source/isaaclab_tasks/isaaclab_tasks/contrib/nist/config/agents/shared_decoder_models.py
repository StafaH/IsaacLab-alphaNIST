# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State and visual actors with a common action decoder for concurrent PPO."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import HiddenState
from rsl_rl.utils import resolve_callable, unpad_trajectories
from tensordict import TensorDict

from .models import SimBaModel, SimBaNetwork

POLICY_BRANCH = "shared_decoder_branch"
"""Training-only observation: zero selects vision and one selects state."""
STATE_LATENT_TARGET = "shared_decoder_target"
"""Training-only state embedding captured by the rollout policy."""


class SharedDecoderActor(MLPModel):
    """Encode state or images into a normalized latent consumed by one decoder.

    An observation without :data:`POLICY_BRANCH` uses only the visual path. Privileged
    observations are therefore unnecessary for inference. Both paths receive PPO
    gradients; alignment targets are captured separately during rollout collection.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        visual_model_cfg: dict,
        state_model_cfg: dict,
        distribution_cfg: dict,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        expansion_factor: int = 4,
        activation: str = "swish",
    ) -> None:
        """Create modality encoders and the shared action distribution.

        Args:
            obs: Example observations with a leading environment dimension.
            obs_groups: Observation groups, including ``actor`` and ``state_actor``.
            obs_set: Visual observation set, normally ``actor``.
            output_dim: Number of action components.
            visual_model_cfg: Existing SimBa configuration for image features.
            state_model_cfg: Existing SimBa configuration for privileged features.
            distribution_cfg: RSL-RL action distribution configuration.
            latent_dim: Size of the common bottleneck.
            hidden_dim: Decoder hidden width.
            num_blocks: Number of decoder residual blocks.
            expansion_factor: Decoder residual expansion factor.
            activation: Decoder activation name.
        """
        nn.Module.__init__(self)
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        self.latent_dim = latent_dim
        visual_cfg = copy.deepcopy(visual_model_cfg)
        state_cfg = copy.deepcopy(state_model_cfg)
        for cfg in (visual_cfg, state_cfg):
            cfg.pop("class_name", None)
            cfg["distribution_cfg"] = None
        self.visual_encoder = SimBaModel(obs, obs_groups, obs_set, latent_dim, **visual_cfg)
        self.state_encoder = SimBaModel(obs, obs_groups, "state_actor", latent_dim, **state_cfg)
        self.latent_normalizer = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.obs_groups = self.visual_encoder.obs_groups
        if not self.obs_groups:
            raise ValueError("The visual actor requires deployment-available proprioception.")
        self.obs_dim = self.visual_encoder.obs_dim
        cfg = dict(distribution_cfg)
        distribution_class = resolve_callable(cfg.pop("class_name"))
        self.distribution = distribution_class(output_dim, **cfg)
        self.mlp = SimBaNetwork(
            self.obs_dim + latent_dim,
            self.distribution.input_dim,
            hidden_dim,
            num_blocks,
            expansion_factor,
            activation,
        )
        self.distribution.init_mlp_weights(self.mlp)
        self.visual_latent: torch.Tensor | None = None
        self.state_latent: torch.Tensor | None = None

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Return normalized proprioception and the selected modality embedding."""
        self.visual_latent = self.latent_normalizer(self.visual_encoder(obs))
        latent = self.visual_latent
        if POLICY_BRANCH in obs.keys():
            self.state_latent = self.latent_normalizer(self.state_encoder(obs))
            latent = torch.where(obs[POLICY_BRANCH].bool(), self.state_latent, latent)
        proprio = self.visual_encoder.obs_normalizer(torch.cat([obs[group] for group in self.obs_groups], dim=-1))
        return torch.cat((proprio, latent), dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update each encoder's input statistics."""
        self.visual_encoder.update_normalization(obs)
        self.state_encoder.update_normalization(obs)

    def accumulate_normalization(self, obs: TensorDict) -> None:
        """Accumulate input moments without changing the rollout normalization frame."""
        self.visual_encoder.accumulate_normalization(obs)
        self.state_encoder.accumulate_normalization(obs)

    def as_jit(self) -> nn.Module:
        """Export visual inference without state encoders or routing inputs."""
        return _SharedDecoderVisualExport(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return the visual-only ONNX wrapper and its input metadata."""
        return _SharedDecoderVisualOnnx(self, verbose)


class SeparateDecoderActor(SharedDecoderActor):
    """Ablate decoder sharing while retaining encoders, alignment, and exploration.

    State and visual decoders start with identical weights but receive independent
    PPO gradients. The Gaussian exploration scale remains shared, isolating action
    decoder sharing as the experimental change. Inference and export use vision.
    """

    def __init__(self, *args, **kwargs) -> None:
        """Create a separately trainable copy of the action decoder for state inputs."""
        super().__init__(*args, **kwargs)
        self.state_decoder = copy.deepcopy(self.mlp)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        """Decode each path independently while preserving the actor likelihood API."""
        if POLICY_BRANCH not in obs.keys():
            return super().forward(obs, masks, hidden_state, stochastic_output)
        obs = unpad_trajectories(obs, masks) if masks is not None else obs
        latent = self.get_latent(obs, hidden_state=hidden_state)
        visual_output = self.mlp(latent)
        state_output = self.state_decoder(latent)
        branch = obs[POLICY_BRANCH].bool()
        while branch.ndim < visual_output.ndim:
            branch = branch.unsqueeze(-1)
        output = torch.where(branch, state_output, visual_output)
        if stochastic_output:
            self.distribution.update(output)
            return self.distribution.sample()
        return self.distribution.deterministic_output(output)


class SharedDecoderCritic(SimBaModel):
    """Predict separate visual-policy and state-policy returns from privileged inputs."""

    def __init__(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int, **kwargs
    ) -> None:
        """Create a privileged trunk with one output per behavior policy."""
        super().__init__(obs, obs_groups, obs_set, 2, **kwargs)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        """Select the value head corresponding to the generating policy."""
        values = super().forward(obs, masks, hidden_state)
        if POLICY_BRANCH not in obs.keys():
            return values[..., :1]
        return values.gather(-1, obs[POLICY_BRANCH].long())


class _SharedDecoderVisualExport(nn.Module):
    """Export the two- or three-camera actor using existing image export wrappers."""

    def __init__(self, model: SharedDecoderActor) -> None:
        super().__init__()
        self.visual_encoder = model.visual_encoder.as_jit()
        self.obs_normalizer = copy.deepcopy(model.visual_encoder.obs_normalizer)
        self.latent_normalizer = copy.deepcopy(model.latent_normalizer)
        self.decoder = copy.deepcopy(model.mlp)
        self.deterministic_output = model.distribution.as_deterministic_output_module()

    def forward(
        self, proprio: torch.Tensor, image_1: torch.Tensor, image_2: torch.Tensor, image_3: torch.Tensor | None = None
    ) -> torch.Tensor:
        latent = self.latent_normalizer(self.visual_encoder(proprio, image_1, image_2, image_3))
        return self.deterministic_output(self.decoder(torch.cat((self.obs_normalizer(proprio), latent), dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        """Reset inference state (the actor uses explicit observation histories)."""
        pass


class _SharedDecoderVisualOnnx(_SharedDecoderVisualExport):
    is_recurrent = False

    def __init__(self, model: SharedDecoderActor, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose
        self.state_dim = model.obs_dim
        self.image_groups = model.visual_encoder.encoded_obs_groups
        self.image_shapes = [model.visual_encoder.encoder_input_shapes[group] for group in self.image_groups]

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        """Return representative deployment inputs."""
        return (torch.zeros(1, self.state_dim), *(torch.zeros(1, *shape) for shape in self.image_shapes))

    @property
    def input_names(self) -> list[str]:
        """Names of deployment inputs."""
        return ["obs", *self.image_groups]

    @property
    def output_names(self) -> list[str]:
        """Name of the action output."""
        return ["actions"]
