# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Experimental joint-action mixture likelihood for Factory distillation.

Components share a fixed likelihood variance. Rollout noise is configured
separately, so fitting multiple behaviors does not increase exploration noise.
"""

from __future__ import annotations

import math

import torch
from rsl_rl.algorithms import Distillation
from rsl_rl.modules import HiddenState
from rsl_rl.modules.distribution import Distribution
from tensordict import TensorDict

from .models import SimBaModel


class JointGaussianMixture(Distribution):
    """Fit whole-action modes and execute one component with a minimum dwell time.

    Likelihood is over normalized controller commands, including the gripper.
    Evaluation selects a component mean, never the mixture expectation. Runtime
    mode state is per environment and is deliberately absent from checkpoints.
    This distribution is for distillation, not PPO (no analytic mixture KL).
    """

    def __init__(
        self,
        output_dim: int,
        num_modes: int = 3,
        likelihood_std: float = 1.0,
        rollout_std: float = 0.1,
        mode_hold_steps: int = 8,
    ) -> None:
        super().__init__(output_dim)
        if output_dim < 1 or num_modes < 1 or likelihood_std <= 0 or rollout_std < 0 or mode_hold_steps < 1:
            raise ValueError("Require positive dimensions, likelihood std and dwell, and nonnegative rollout std.")
        self.num_modes = num_modes
        self.likelihood_std = likelihood_std
        self.rollout_std = rollout_std
        self.mode_hold_steps = mode_hold_steps
        self._active_mode: torch.Tensor | None = None
        self._remaining: torch.Tensor | None = None

    @property
    def input_dim(self) -> int:
        return self.num_modes * (self.output_dim + 1)

    def update(self, mlp_output: torch.Tensor) -> None:
        """Decode weights and means without changing the active rollout mode."""
        self.log_weights = mlp_output[..., : self.num_modes].log_softmax(-1)
        self.means = mlp_output[..., self.num_modes :].reshape(-1, self.num_modes, self.output_dim)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Return joint mixture log likelihood, retaining cross-joint mode identity."""
        standardized = (outputs[:, None] - self.means) / self.likelihood_std
        component_log_prob = -0.5 * standardized.square().sum(-1)
        component_log_prob -= self.output_dim * math.log(self.likelihood_std * math.sqrt(2 * math.pi))
        return torch.logsumexp(self.log_weights + component_log_prob, dim=-1)

    def _selected_mean(self, persistent: bool) -> torch.Tensor:
        selected = self.log_weights.argmax(-1)
        if persistent:
            if self._active_mode is None or self._active_mode.shape != selected.shape:
                self._active_mode = selected.clone()
                self._remaining = torch.zeros_like(selected)
            renew = self._remaining <= 0
            self._active_mode = torch.where(renew, selected, self._active_mode)
            self._remaining = torch.where(renew, self.mode_hold_steps, self._remaining) - 1
            selected = self._active_mode
        return self.means[torch.arange(len(selected), device=selected.device), selected]

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Select the highest-weight component mean without advancing control state."""
        self.update(mlp_output)
        return self._selected_mean(persistent=False)

    def sample(self) -> torch.Tensor:
        """Sample the fitted density; rollout control uses separate mode-following logic."""
        mode = torch.distributions.Categorical(logits=self.log_weights).sample()
        mean = self.means[torch.arange(len(mode), device=mode.device), mode]
        return mean + self.likelihood_std * torch.randn_like(mean)

    def control_output(self, stochastic: bool = False) -> torch.Tensor:
        """Follow one mode with optional exploration noise independent of likelihood variance."""
        mean = self._selected_mean(persistent=True)
        return mean + self.rollout_std * torch.randn_like(mean) if stochastic else mean

    def reset(self, dones: torch.Tensor | None = None) -> None:
        """Release mode commitment at episode boundaries."""
        if dones is None:
            self._active_mode = None
            self._remaining = None
        elif self._remaining is not None:
            self._remaining[dones.bool().flatten()] = 0

    @property
    def mean(self) -> torch.Tensor:
        """Return the mixture expectation for diagnostics, not for control."""
        return (self.log_weights.exp()[..., None] * self.means).sum(-2)

    @property
    def std(self) -> torch.Tensor:
        """Return marginal fitted-density standard deviations."""
        variance = (self.log_weights.exp()[..., None] * (self.means - self.mean[:, None]).square()).sum(-2)
        return (variance + self.likelihood_std**2).sqrt()

    @property
    def entropy(self) -> torch.Tensor:
        raise NotImplementedError("Joint mixture entropy has no closed form.")

    @property
    def mode_entropy(self) -> torch.Tensor:
        """Return categorical entropy of the mode weights."""
        return -(self.log_weights.exp() * self.log_weights).sum(-1)

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        return self.log_weights, self.means

    def as_deterministic_output_module(self) -> torch.nn.Module:
        raise NotImplementedError("Mixture playback must retain per-environment dwell state; use the Python model.")


class MixtureSimBaModel(SimBaModel):
    """Reset the mixture's mode commitment when an environment terminates."""

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        """Fit statelessly; execute a persistent component with separately controlled noise."""
        actions = super().forward(obs, masks, hidden_state, stochastic_output=False)
        if torch.is_grad_enabled():
            return actions
        return self.distribution.control_output(stochastic=stochastic_output)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        self.distribution.reset(dones)

    @property
    def output_std(self) -> torch.Tensor:
        """Report actual rollout noise, independently of the fitted likelihood variance."""
        return torch.full_like(self.distribution.mean, self.distribution.rollout_std)


class MixtureDistillation(Distillation):
    """Optimize joint likelihood while retaining the existing rollout/update loop.

    ``behavior`` remains selected-mode MSE for comparison; ``mixture_nll`` is the
    unscaled negative log likelihood per action dimension. Optimization uses
    twice NLL, so a one-component unit-variance mixture has the MSE gradient.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(self.student.distribution, JointGaussianMixture):
            raise TypeError("MixtureDistillation requires JointGaussianMixture.")
        self.loss_fn = self._likelihood_loss
        self._diagnostics: list[torch.Tensor] = []
        self._previous_mode: torch.Tensor | None = None
        self._mode_counts = torch.zeros(self.student.distribution.num_modes, device=self.device)
        self._switch_counts = torch.zeros(2, device=self.device)

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Collect mode occupancy and switches, excluding episode boundaries."""
        actions = super().act(obs)
        mode = self.student.distribution._active_mode
        self._mode_counts += torch.bincount(mode, minlength=len(self._mode_counts))
        if self._previous_mode is not None:
            valid = self._previous_mode >= 0
            self._switch_counts += torch.stack(((valid & (mode != self._previous_mode)).sum(), valid.sum()))
        self._previous_mode = mode.clone()
        return actions

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict,
    ) -> None:
        """Exclude new episodes from the next mode-switch comparison."""
        super().process_env_step(obs, rewards, dones, extras)
        if self._previous_mode is not None:
            self._previous_mode[dones.bool().flatten()] = -1

    def _likelihood_loss(self, actions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        distribution = self.student.distribution
        nll = -distribution.log_prob(target).mean() / target.shape[-1]
        with torch.no_grad():
            self._diagnostics.append(
                torch.stack(
                    (
                        (actions - target).square().mean(),
                        nll.detach(),
                        distribution.mode_entropy.mean(),
                        distribution.log_weights.exp().amax(-1).mean(),
                    )
                )
            )
        return 2 * nll

    def update(self) -> dict[str, float]:
        """Preserve rollout commitments while the base optimizer iterates through stored episodes."""
        distribution = self.student.distribution
        mode, remaining = distribution._active_mode, distribution._remaining
        # Base update resets model state while replaying stored transitions.
        mode = None if mode is None else mode.clone()
        remaining = None if remaining is None else remaining.clone()
        self._diagnostics.clear()
        try:
            super().update()
        finally:
            distribution._active_mode, distribution._remaining = mode, remaining
        metrics = torch.stack(self._diagnostics).mean(0)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(metrics)
            metrics /= self.gpu_world_size
        self._diagnostics.clear()
        rollout = torch.cat((self._switch_counts, self._mode_counts))
        if self.is_multi_gpu:
            torch.distributed.all_reduce(rollout)
        losses = dict(zip(("behavior", "mixture_nll", "mixture_mode_entropy", "mixture_max_weight"), metrics.tolist()))
        losses["mixture_rollout_switch_rate"] = (rollout[0] / rollout[1].clamp_min(1)).item()
        frequencies = rollout[2:] / rollout[2:].sum().clamp_min(1)
        losses.update({f"mixture_rollout_mode_{i}": value for i, value in enumerate(frequencies.tolist())})
        self._mode_counts.zero_()
        self._switch_counts.zero_()
        return losses
