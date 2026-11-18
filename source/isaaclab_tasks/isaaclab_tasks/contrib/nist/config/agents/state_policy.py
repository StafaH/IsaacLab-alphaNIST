# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Controller-aware Gaussian exploration for camera-free Factory policies."""

from __future__ import annotations

import math

import torch
from rsl_rl.modules import HiddenState
from rsl_rl.modules.distribution import Distribution
from tensordict import TensorDict
from torch import nn
from torch.distributions import Normal, kl_divergence

from ...mdp.decision_control import FACTORY_DECISION_ACTION_CAPS
from .models import SimBaModel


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
        """Export executed commands with the same caps and cooldown holding as the task."""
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
        self.register_buffer("caps", next(model.parameters()).detach().new_tensor(FACTORY_DECISION_ACTION_CAPS))
        self.state_dim = model.obs_dim
        self.geometry_shape = model.encoder_input_shapes["perception"]
        self.verbose = verbose

    def forward(self, policy: torch.Tensor, perception: torch.Tensor) -> torch.Tensor:
        """Convert requested means into the capped commands executed by the environment."""
        actions = self.desired(policy, perception).clamp(-self.caps, self.caps)
        gripper = torch.where(policy[..., -1:] <= 0.0, actions[..., 7:], 2.0 * policy[..., -2:-1] - 1.0)
        return torch.cat((actions[..., :7], gripper), dim=-1)

    @torch.jit.export
    def reset(self) -> None:
        self.desired.reset()

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.caps.new_zeros((1, self.state_dim)), self.caps.new_zeros((1, *self.geometry_shape))

    @property
    def input_names(self) -> list[str]:
        return ["policy", "perception"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
