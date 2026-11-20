# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State and visual encoders feeding one shared action decoder."""

from __future__ import annotations

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import HiddenState
from rsl_rl.utils import resolve_callable, unpad_trajectories
from tensordict import TensorDict
from torch import nn

from .models import SimBaModel, SimBaNetwork

POLICY_BRANCH = "shared_decoder_branch"
"""Training-only observation of shape ``[N, 1]``: zero selects vision, one selects state."""


class SharedDecoderActor(MLPModel):
    """Encode each modality into a common latent consumed by one action decoder.

    Both branches also receive the visual model's normalized passthrough inputs
    (proprioception). Omitting :data:`POLICY_BRANCH` selects visual-only inference,
    which requires no privileged state observations. The collector owns branch
    selection; this model does not decide when to switch controllers.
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
        """Build modality encoders, a normalized bottleneck and a distribution head.

        Args:
            obs: Example observations with a leading environment dimension.
            obs_groups: Observation sets including the visual set and ``state_actor``.
            obs_set: Visual observation set, normally ``actor``.
            output_dim: Number of action components.
            visual_model_cfg: SimBa encoder configuration for deployment inputs.
            state_model_cfg: SimBa encoder configuration for privileged state inputs.
            distribution_cfg: RSL-RL action distribution configuration.
            latent_dim: Shared bottleneck dimension.
            hidden_dim: Shared decoder width.
            num_blocks: Number of residual decoder blocks.
            expansion_factor: Decoder residual expansion factor.
            activation: Decoder activation name.
        """
        nn.Module.__init__(self)
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        self.latent_dim = latent_dim
        visual_cfg, state_cfg = copy.deepcopy(visual_model_cfg), copy.deepcopy(state_model_cfg)
        for cfg in (visual_cfg, state_cfg):
            cfg.pop("class_name", None)
            cfg["distribution_cfg"] = None
        self.visual_encoder = SimBaModel(obs, obs_groups, obs_set, latent_dim, **visual_cfg)
        self.state_encoder = SimBaModel(obs, obs_groups, "state_actor", latent_dim, **state_cfg)
        self.latent_normalizer = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.obs_groups = self.visual_encoder.obs_groups
        if not self.obs_groups:
            raise ValueError("SharedDecoderActor requires deployment-available proprioception.")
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
        """Select a modality embedding and append deployment proprioception."""
        self.visual_latent = self.latent_normalizer(self.visual_encoder(obs))
        latent = self.visual_latent
        self.state_latent = None
        if POLICY_BRANCH in obs.keys():
            self.state_latent = self.latent_normalizer(self.state_encoder(obs))
            latent = torch.where(obs[POLICY_BRANCH].bool(), self.state_latent, latent)
        proprio = self.visual_encoder.obs_normalizer(torch.cat([obs[group] for group in self.obs_groups], dim=-1))
        return torch.cat((proprio, latent), dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update both encoders' input statistics during training."""
        self.visual_encoder.update_normalization(obs)
        self.state_encoder.update_normalization(obs)

    def accumulate_normalization(self, obs: TensorDict) -> None:
        """Accumulate input statistics without changing the active rollout frame."""
        self.visual_encoder.accumulate_normalization(obs)
        self.state_encoder.accumulate_normalization(obs)

    def as_jit(self) -> nn.Module:
        """Export the two-wrist visual actor without state inputs or routing metadata."""
        return _SharedDecoderVisualExport(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return the visual-only actor with ONNX input metadata."""
        return _SharedDecoderVisualOnnx(self, verbose)


class SharedDecoderCritic(SimBaModel):
    """Predict each behavior branch's return from privileged observations."""

    def __init__(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int, **kwargs
    ) -> None:
        if output_dim != 1:
            raise ValueError("SharedDecoderCritic returns one selected value per environment.")
        super().__init__(obs, obs_groups, obs_set, 2, **kwargs)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        """Select the value head corresponding to the generating branch."""
        obs = unpad_trajectories(obs, masks) if masks is not None else obs
        values = super().forward(obs, hidden_state=hidden_state)
        if POLICY_BRANCH not in obs.keys():
            return values[..., :1]
        return values.gather(-1, obs[POLICY_BRANCH].long())


class _SharedDecoderVisualExport(nn.Module):
    """Standalone visual inference with no retained privileged encoder."""

    def __init__(self, model: SharedDecoderActor) -> None:
        super().__init__()
        visual = model.visual_encoder
        if len(visual.encoded_obs_groups) != 2:
            raise ValueError("Shared-decoder export requires exactly two wrist-image groups.")
        first, second = visual.encoded_obs_groups
        self.obs_normalizer = copy.deepcopy(visual.obs_normalizer)
        self.first_normalizer = copy.deepcopy(visual.encoder_normalizers[first])
        self.second_normalizer = copy.deepcopy(visual.encoder_normalizers[second])
        self.first_encoder = copy.deepcopy(visual.encoders[first])
        self.second_encoder = copy.deepcopy(visual.encoders[second])
        self.visual_head = copy.deepcopy(visual.mlp)
        self.latent_normalizer = copy.deepcopy(model.latent_normalizer)
        self.decoder = copy.deepcopy(model.mlp)
        self.deterministic_output = model.distribution.as_deterministic_output_module()

    def forward(self, proprio: torch.Tensor, image_1: torch.Tensor, image_2: torch.Tensor) -> torch.Tensor:
        """Return requested actions from deployment observations only."""
        proprio = self.obs_normalizer(proprio)
        first = self.first_encoder(self.first_normalizer(image_1))
        second = self.second_encoder(self.second_normalizer(image_2))
        latent = self.latent_normalizer(self.visual_head(torch.cat((proprio, first, second), dim=-1)))
        return self.deterministic_output(self.decoder(torch.cat((proprio, latent), dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        """Reset recurrent state (no-op; histories are explicit observations)."""
        pass


class _SharedDecoderVisualOnnx(_SharedDecoderVisualExport):
    is_recurrent = False

    def __init__(self, model: SharedDecoderActor, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose
        self.state_dim = model.obs_dim
        self.image_groups = list(model.visual_encoder.encoded_obs_groups)
        self.image_shapes = [model.visual_encoder.encoder_input_shapes[group] for group in self.image_groups]

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        """Return representative deployment inputs for ONNX tracing."""
        return (torch.zeros(1, self.state_dim), *(torch.zeros(1, *shape) for shape in self.image_shapes))

    @property
    def input_names(self) -> list[str]:
        return ["proprio", *self.image_groups]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
