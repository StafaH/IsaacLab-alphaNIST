# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Controller-aware arm distributions and camera-free Factory policy inference."""

from __future__ import annotations

import math

import torch
from rsl_rl.modules import HiddenState
from rsl_rl.modules.distribution import Distribution
from tensordict import TensorDict
from torch import nn
from torch.distributions import Beta, Normal, kl_divergence

from .models import SimBaModel


class FactoryDecisionHeteroscedasticDistribution(Distribution):
    """Seven Gaussian arm actions and a gripper decision only when its controller is ready.

    The network emits seven means, seven log standard deviations, and one gripper mean.
    The gripper has one learned log standard deviation. Cooldown steps hold its accepted
    command and exclude it from likelihood, entropy, and KL. Requested actions remain
    unbounded; standard-deviation bounds control exploration rather than command limits.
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
        self.normal = Normal(mean, torch.cat((arm_std, gripper_std), -1), validate_args=False)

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
        return _FactoryStateMean()

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Sum action log probabilities, excluding cooldown gripper commands."""
        values = self.normal.log_prob(outputs)
        return values[..., :7].sum(-1) + (values[..., 7:] * self.ready).sum(-1)

    def kl_divergence(self, old_params: tuple, new_params: tuple) -> torch.Tensor:
        """Return KL with the gripper masked by the rollout-time acceptance flag."""
        old_mean, old_std, old_ready, _ = old_params
        new_mean, new_std, _, _ = new_params
        values = kl_divergence(
            Normal(old_mean, old_std, validate_args=False), Normal(new_mean, new_std, validate_args=False)
        )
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

    def __init__(
        self,
        output_dim: int,
        arm_action_caps: tuple[float, ...],
        init_arm_std: float = 1.0,
        init_gripper_std: float = 1.0,
        gripper_std_range: tuple[float, float] = (0.05, 2.0),
    ) -> None:
        """Initialize symmetric arm exploration and Gaussian gripper exploration.

        Args:
            output_dim: Must be eight: seven arm commands and one gripper command.
            arm_action_caps: Seven positive symmetric bounds, in policy-action units.
            init_arm_std: Initial standard deviation for each arm joint, in policy units.
            init_gripper_std: Initial Gaussian gripper standard deviation.
            gripper_std_range: Inclusive bounds for gripper deviation only. Beta arm
                variance is learned through its concentrations and is not clamped here.
        """
        super().__init__(output_dim)
        if output_dim != 8:
            raise ValueError("Factory decision policies require seven arm actions and one gripper action.")
        caps = torch.tensor(arm_action_caps, dtype=torch.float32)
        if caps.shape != (7,) or not torch.isfinite(caps).all() or not (caps > 0).all():
            raise ValueError("arm_action_caps must contain seven finite positive bounds.")
        if not math.isfinite(init_arm_std) or init_arm_std <= 0:
            raise ValueError("init_arm_std must be finite and positive.")
        if not 0 < gripper_std_range[0] <= init_gripper_std <= gripper_std_range[1] or not math.isfinite(
            gripper_std_range[1]
        ):
            raise ValueError("Gripper deviations must satisfy 0 < min <= initial <= max < infinity.")
        self.log_std_range = (math.log(gripper_std_range[0]), math.log(gripper_std_range[1]))
        self.log_std_param = nn.Parameter(torch.full((1,), math.log(init_gripper_std)))
        self.register_buffer("caps", caps)
        concentration = (caps.square() / init_arm_std**2 - 1.0) / 2.0
        if not torch.isfinite(concentration).all() or not (concentration > 1.0).all():
            raise ValueError("init_arm_std must give finite concentrations above one for every arm cap.")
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
        self.arm = Beta(self.alpha, self.beta, validate_args=False)
        self.grip = Normal(output[..., 14:], self.log_std_param.clamp(*self.log_std_range).exp(), validate_args=False)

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
        arm = kl_divergence(
            Beta(old_alpha, old_beta, validate_args=False), Beta(new_alpha, new_beta, validate_args=False)
        ).sum(-1)
        gripper = kl_divergence(
            Normal(old_mean, old_std, validate_args=False), Normal(new_mean, new_std, validate_args=False)
        )
        return arm + (gripper * old_ready).sum(-1)

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Set symmetric concentrations to match ``init_arm_std`` and start action means at zero."""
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
    """State/geometry SimBa actor with raw controller state in the last two policy features."""

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Read readiness before normalization; MLPModel.forward already unpads observations."""
        controller = obs["policy"][..., -2:]
        self.distribution.set_controller_state(controller[..., 1:] <= 0.0, 2.0 * controller[..., :1] - 1.0)
        return super().get_latent(obs, masks, hidden_state)

    def as_jit(self) -> nn.Module:
        """Export requested mean commands with the accepted gripper held during cooldown."""
        return _FactoryStateExport(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return the same inference contract with ONNX input metadata."""
        return _FactoryStateExport(self, verbose)


class _FactoryStateMean(nn.Module):
    def forward(self, output: torch.Tensor) -> torch.Tensor:
        return torch.cat((output[..., :7], output[..., 14:]), dim=-1)


class _FactoryStateExport(nn.Module):
    def __init__(self, model: FactoryStateDecisionActor, verbose: bool = False) -> None:
        super().__init__()
        self.desired = SimBaModel.as_jit(model)
        self.state_dim = model.obs_dim
        self.geometry_shape = model.encoder_input_shapes["perception"]
        self.verbose = verbose

    def forward(self, policy: torch.Tensor, perception: torch.Tensor) -> torch.Tensor:
        """Return unbounded requested means, holding the gripper command during cooldown."""
        actions = self.desired(policy, perception)
        gripper = torch.where(policy[..., -1:] <= 0.0, actions[..., 7:], 2.0 * policy[..., -2:-1] - 1.0)
        return torch.cat((actions[..., :7], gripper), dim=-1)

    @torch.jit.export
    def reset(self) -> None:
        self.desired.reset()

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        parameter = next(self.desired.parameters())
        return parameter.new_zeros((1, self.state_dim)), parameter.new_zeros((1, *self.geometry_shape))

    @property
    def input_names(self) -> list[str]:
        return ["policy", "perception"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class _FactoryDecisionBetaMean(nn.Module):
    def __init__(self, caps: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("caps", caps.detach().clone())

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        alpha = torch.nn.functional.softplus(output[..., :7]) + 1.0
        beta = torch.nn.functional.softplus(output[..., 7:14]) + 1.0
        arm = (2.0 * alpha / (alpha + beta) - 1.0) * self.caps
        return torch.cat((arm, output[..., 14:]), -1)
