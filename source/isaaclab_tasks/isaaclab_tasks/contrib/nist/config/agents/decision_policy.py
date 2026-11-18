# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Decision-aware arm exploration and rate-limited gripper inference for Factory."""

from __future__ import annotations

import math

import torch
from rsl_rl.modules import HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict
from torch import nn
from torch.distributions import Beta, Normal, kl_divergence

from ...mdp.decision_control import FACTORY_DECISION_ACTION_CAPS
from .models import SimBaModel
from .shared_decoder_models import SharedDecoderActor


class FactoryDecisionHeteroscedasticDistribution(Distribution):
    """Seven Gaussian arm actions and a gripper decision only when its controller is ready.

    The network emits seven means, seven log standard deviations, and one gripper mean.
    The gripper has one learned log standard deviation. Cooldown steps hold its accepted
    command and exclude it from likelihood, entropy, and KL. Action clipping is handled
    by the environment, preserving the likelihood of the requested Gaussian arm actions.
    """

    def __init__(self, output_dim: int, init_std: float = 1.0, std_range: tuple[float, float] = (0.05, 2.0)) -> None:
        """Initialize exploration in normalized policy-action units.

        Args:
            output_dim: Must be eight: seven arm commands and one gripper command.
            init_std: Initial standard deviation for every action component.
            std_range: Inclusive positive standard-deviation bounds.
        """
        super().__init__(output_dim)
        if output_dim != 8:
            raise ValueError("Factory decision policies require seven arm actions and one gripper action.")
        if not 0.0 < std_range[0] <= init_std <= std_range[1] or not math.isfinite(std_range[1]):
            raise ValueError("Standard deviations must satisfy 0 < min <= initial <= max < infinity.")
        self.init_std = init_std
        self.log_std_range = (math.log(std_range[0]), math.log(std_range[1]))
        self.log_std_param = nn.Parameter(torch.full((1,), math.log(init_std)))

    @property
    def input_dim(self) -> int:
        """Number of network outputs required for the distribution."""
        return 15

    @property
    def mean(self) -> torch.Tensor:
        """Mean arm actions and the mean or held gripper command, shape [N, 8]."""
        return torch.cat((self.normal.mean[..., :7], torch.where(self.ready, self.normal.mean[..., 7:], self.held)), -1)

    @property
    def std(self) -> torch.Tensor:
        """Action standard deviations, with zero gripper deviation during cooldown, shape [N, 8]."""
        return torch.cat((self.normal.stddev[..., :7], self.normal.stddev[..., 7:] * self.ready), -1)

    @property
    def entropy(self) -> torch.Tensor:
        """Sum entropy over decisions that can affect the controller, shape [N]."""
        values = self.normal.entropy()
        return values[..., :7].sum(-1) + (values[..., 7:] * self.ready).sum(-1)

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """Gaussian parameters and controller state retained by PPO storage."""
        return self.normal.mean, self.normal.stddev, self.ready.float(), self.held

    def set_controller_state(self, ready: torch.Tensor, held: torch.Tensor) -> None:
        """Set acceptance flags and held signed commands, each shaped [N, 1]."""
        self.ready = ready
        self.held = held

    def update(self, output: torch.Tensor) -> None:
        """Decode means and bounded log standard deviations from network outputs."""
        mean = torch.cat((output[..., :7], output[..., 14:]), -1)
        arm_std = output[..., 7:14].clamp(*self.log_std_range).exp()
        gripper_std = self.log_std_param.clamp(*self.log_std_range).exp().expand_as(output[..., 14:])
        self.normal = Normal(mean, torch.cat((arm_std, gripper_std), -1))

    def sample(self) -> torch.Tensor:
        """Sample arm actions and either sample or hold the gripper command."""
        values = self.normal.sample()
        return torch.cat((values[..., :7], torch.where(self.ready, values[..., 7:], self.held)), -1)

    def deterministic_output(self, output: torch.Tensor) -> torch.Tensor:
        """Return mean actions with the accepted gripper held during cooldown."""
        mean = torch.cat((output[..., :7], output[..., 14:]), -1)
        return torch.cat((mean[..., :7], torch.where(self.ready, mean[..., 7:], self.held)), -1)

    def as_deterministic_output_module(self) -> nn.Module:
        """Return mean extraction; the policy export separately applies controller state."""
        return _FactoryDecisionMean()

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Sum action log probabilities, excluding cooldown gripper commands."""
        values = self.normal.log_prob(outputs)
        return values[..., :7].sum(-1) + (values[..., 7:] * self.ready).sum(-1)

    def kl_divergence(self, old_params: tuple, new_params: tuple) -> torch.Tensor:
        """Return KL with the gripper masked by the rollout-time acceptance flag."""
        old_mean, old_std, old_ready, _ = old_params
        new_mean, new_std, _, _ = new_params
        values = kl_divergence(Normal(old_mean, old_std), Normal(new_mean, new_std))
        return values[..., :7].sum(-1) + (values[..., 7:] * old_ready).sum(-1)

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Start all action means at zero and standard deviations at ``init_std``."""
        projection = next(child for child in reversed(list(mlp.modules())) if isinstance(child, nn.Linear))
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
        with torch.no_grad():
            projection.bias[7:14].fill_(math.log(self.init_std))


class FactoryDecisionBetaDistribution(Distribution):
    """Bounded Beta arm exploration and a Gaussian gripper with cooldown masking.

    The network emits seven alpha logits, seven beta logits and one gripper mean.
    Softplus plus one keeps both arm concentrations above one. Arm actions use
    the original policy units and calibrated bounds; only gripper decisions use
    the learned global log standard deviation and its configured bounds.
    """

    def __init__(self, output_dim: int, init_std: float = 1.0, std_range: tuple[float, float] = (0.05, 2.0)) -> None:
        """Initialize symmetric arm exploration and Gaussian gripper exploration.

        Args:
            output_dim: Must be eight: seven arm commands and one gripper command.
            init_std: Initial standard deviation in policy-action units.
            std_range: Inclusive positive standard-deviation bounds for the gripper.
        """
        super().__init__(output_dim)
        if output_dim != 8:
            raise ValueError("Factory decision policies require seven arm actions and one gripper action.")
        if not 0.0 < std_range[0] <= init_std <= std_range[1] or not math.isfinite(std_range[1]):
            raise ValueError("Standard deviations must satisfy 0 < min <= initial <= max < infinity.")
        self.log_std_range = (math.log(std_range[0]), math.log(std_range[1]))
        self.log_std_param = nn.Parameter(torch.full((1,), math.log(init_std)))
        self.register_buffer("caps", torch.tensor(FACTORY_DECISION_ACTION_CAPS[:7]))
        concentration = (self.caps.square() / init_std**2 - 1.0) / 2.0
        if not (concentration > 1.0).all():
            raise ValueError("Initial arm standard deviation is too large for unimodal Beta exploration.")
        self.register_buffer("initial_concentration", concentration)

    @property
    def input_dim(self) -> int:
        """Number of network outputs required for the distribution."""
        return 15

    @property
    def mean(self) -> torch.Tensor:
        """Mean bounded arm actions and the mean or held gripper command, shape [N, 8]."""
        arm = (2.0 * self.arm.mean - 1.0) * self.caps
        return torch.cat((arm, torch.where(self.ready, self.grip.mean, self.held)), -1)

    @property
    def std(self) -> torch.Tensor:
        """Action standard deviations, with zero gripper deviation during cooldown, shape [N, 8]."""
        return torch.cat((2.0 * self.caps * self.arm.stddev, self.grip.stddev * self.ready), -1)

    @property
    def entropy(self) -> torch.Tensor:
        """Decision entropy including the Beta action transformation's scale."""
        arm = self.arm.entropy() + torch.log(2.0 * self.caps)
        return arm.sum(-1) + (self.grip.entropy() * self.ready).sum(-1)

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """Beta concentrations, Gaussian parameters and rollout controller state."""
        return self.alpha, self.beta, self.grip.mean, self.grip.stddev, self.ready.float(), self.held

    def set_controller_state(self, ready: torch.Tensor, held: torch.Tensor) -> None:
        """Set acceptance flags and held signed commands, each shaped [N, 1]."""
        self.ready = ready
        self.held = held

    def update(self, output: torch.Tensor) -> None:
        """Decode state-dependent Beta concentrations and the Gaussian gripper mean."""
        self.alpha = torch.nn.functional.softplus(output[..., :7]) + 1.0
        self.beta = torch.nn.functional.softplus(output[..., 7:14]) + 1.0
        self.arm = Beta(self.alpha, self.beta)
        self.grip = Normal(output[..., 14:], self.log_std_param.clamp(*self.log_std_range).exp())

    def sample(self) -> torch.Tensor:
        """Sample bounded arm actions and either sample or hold the gripper command."""
        arm = (2.0 * self.arm.sample() - 1.0) * self.caps
        gripper = torch.where(self.ready, self.grip.sample(), self.held)
        return torch.cat((arm, gripper), -1)

    def deterministic_output(self, output: torch.Tensor) -> torch.Tensor:
        """Return bounded arm means and hold the accepted gripper during cooldown."""
        alpha = torch.nn.functional.softplus(output[..., :7]) + 1.0
        beta = torch.nn.functional.softplus(output[..., 7:14]) + 1.0
        arm = (2.0 * alpha / (alpha + beta) - 1.0) * self.caps
        return torch.cat((arm, torch.where(self.ready, output[..., 14:], self.held)), -1)

    def as_deterministic_output_module(self) -> nn.Module:
        """Return exportable Beta mean decoding in the original policy units."""
        return _FactoryDecisionBetaMean(self.caps)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Return transformed action likelihoods, excluding gripper cooldown steps."""
        normalized = ((outputs[..., :7] / self.caps + 1.0) / 2.0).clamp(1.0e-6, 1.0 - 1.0e-6)
        arm = self.arm.log_prob(normalized) - torch.log(2.0 * self.caps)
        return arm.sum(-1) + (self.grip.log_prob(outputs[..., 7:]) * self.ready).sum(-1)

    def kl_divergence(self, old_params: tuple, new_params: tuple) -> torch.Tensor:
        """Return KL with the gripper masked by the rollout-time acceptance flag."""
        old_alpha, old_beta, old_mean, old_std, old_ready, _ = old_params
        new_alpha, new_beta, new_mean, new_std, _, _ = new_params
        arm = kl_divergence(Beta(old_alpha, old_beta), Beta(new_alpha, new_beta)).sum(-1)
        gripper = kl_divergence(Normal(old_mean, old_std), Normal(new_mean, new_std))
        return arm + (gripper * old_ready).sum(-1)

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Set symmetric concentrations to match ``init_std`` and start action means at zero."""
        projection = next(child for child in reversed(list(mlp.modules())) if isinstance(child, nn.Linear))
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
        # Stable inverse softplus avoids overflow for concentrated Beta distributions.
        value = self.initial_concentration - 1.0
        bias = value + torch.log(-torch.expm1(-value))
        with torch.no_grad():
            projection.bias[:7].copy_(bias)
            projection.bias[7:14].copy_(bias)


class FactoryStateDecisionActor(SimBaModel):
    """State-only SimBa actor with controller state in the last two policy features."""

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Refresh the decision mask from raw state before observation normalization."""
        controller = obs["policy"][..., -2:]
        if masks is not None:
            controller = unpad_trajectories(controller, masks)
        self.distribution.set_controller_state(controller[..., 1:] <= 0.0, 2.0 * controller[..., :1] - 1.0)
        return super().get_latent(obs, masks, hidden_state)

    def as_jit(self) -> nn.Module:
        """Export state/geometry inference with command caps and gripper holding."""
        return _FactoryStateDecisionExport(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return the same inference wrapper with ONNX input metadata."""
        return _FactoryStateDecisionExport(self, verbose)


class FactoryDecisionActor(SharedDecoderActor):
    """Shared decoder whose last two proprioception values describe the gripper controller."""

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Set controller state from unnormalized observations before encoding either path."""
        controller = obs["proprio"][..., -2:]
        if masks is not None:
            controller = unpad_trajectories(controller, masks)
        self.distribution.set_controller_state(controller[..., 1:] <= 0.0, 2.0 * controller[..., :1] - 1.0)
        return super().get_latent(obs, masks, hidden_state)

    def as_jit(self) -> nn.Module:
        """Export visual inference with physical action caps and gripper holding."""
        return _FactoryDecisionExport(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return an export wrapper with the same control behavior and ONNX input metadata."""
        return _FactoryDecisionExport(self, verbose)


class _FactoryDecisionBetaMean(nn.Module):
    def __init__(self, caps: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("caps", caps.detach().clone())

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        alpha = torch.nn.functional.softplus(output[..., :7]) + 1.0
        beta = torch.nn.functional.softplus(output[..., 7:14]) + 1.0
        arm = (2.0 * alpha / (alpha + beta) - 1.0) * self.caps
        return torch.cat((arm, output[..., 14:]), -1)


class _FactoryDecisionMean(nn.Module):
    def forward(self, output: torch.Tensor) -> torch.Tensor:
        return torch.cat((output[..., :7], output[..., 14:]), -1)


class _FactoryDecisionExport(nn.Module):
    is_recurrent = False

    def __init__(self, model: FactoryDecisionActor, verbose: bool = False) -> None:
        super().__init__()
        self.desired = SharedDecoderActor.as_jit(model)
        self.register_buffer("caps", torch.tensor(FACTORY_DECISION_ACTION_CAPS))
        self.state_dim = model.obs_dim
        self.image_groups = model.visual_encoder.encoded_obs_groups
        self.image_shapes = [model.visual_encoder.encoder_input_shapes[group] for group in self.image_groups]
        self.verbose = verbose

    def forward(self, proprio: torch.Tensor, image_1: torch.Tensor, image_2: torch.Tensor) -> torch.Tensor:
        actions = self.desired(proprio, image_1, image_2).clamp(-self.caps, self.caps)
        gripper = torch.where(proprio[..., -1:] <= 0.0, actions[..., 7:], 2.0 * proprio[..., -2:-1] - 1.0)
        return torch.cat((actions[..., :7], gripper), -1)

    @torch.jit.export
    def reset(self) -> None:
        self.desired.reset()

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        return (torch.zeros(1, self.state_dim), *(torch.zeros(1, *shape) for shape in self.image_shapes))

    @property
    def input_names(self) -> list[str]:
        return ["proprio"] + self.image_groups

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class _FactoryStateDecisionExport(nn.Module):
    def __init__(self, model: FactoryStateDecisionActor, verbose: bool = False) -> None:
        super().__init__()
        self.desired = SimBaModel.as_jit(model)
        self.register_buffer("caps", torch.tensor(FACTORY_DECISION_ACTION_CAPS))
        self.state_dim = model.obs_dim
        self.geometry_shape = model.encoder_input_shapes["perception"]
        self.verbose = verbose

    def forward(self, state: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        actions = self.desired(state, geometry).clamp(-self.caps, self.caps)
        gripper = torch.where(state[..., -1:] <= 0.0, actions[..., 7:], 2.0 * state[..., -2:-1] - 1.0)
        return torch.cat((actions[..., :7], gripper), dim=-1)

    @torch.jit.export
    def reset(self) -> None:
        self.desired.reset()

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, self.state_dim), torch.zeros(1, *self.geometry_shape)

    @property
    def input_names(self) -> list[str]:
        return ["obs", "perception"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
