# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Distillation with an optional teacher-driven fraction of rollout episodes."""

from __future__ import annotations

import torch
from rsl_rl.algorithms import Distillation
from tensordict import TensorDict


class MixedRolloutDistillation(Distillation):
    """Collect student labels on both student-driven and teacher-driven episodes."""

    def __init__(self, *args, teacher_rollout_prob: float = 0.0, **kwargs) -> None:
        if not 0.0 <= teacher_rollout_prob <= 1.0:
            raise ValueError("teacher_rollout_prob must be in [0, 1].")
        super().__init__(*args, **kwargs)
        self.teacher_rollout_prob = teacher_rollout_prob
        self._teacher_episode_mask: torch.Tensor | None = None
        self._episode_outcomes: torch.Tensor | None = None
        self._rollout_outcomes: torch.Tensor | None = None

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Use one rollout source per episode while retaining the teacher target."""
        student_actions = super().act(obs)
        if self._teacher_episode_mask is None:
            self._teacher_episode_mask = (
                torch.rand(student_actions.shape[0], device=student_actions.device) < self.teacher_rollout_prob
            )
        actions = torch.where(
            self._teacher_episode_mask.unsqueeze(-1), self.transition.privileged_actions, student_actions
        )
        self.transition.actions = actions
        return actions

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        """Resample the rollout source only when an episode ends."""
        # Snapshot logs: the runner retains dictionaries until the rollout is logged.
        extras["log"] = {k: v for k, v in extras.get("log", {}).items() if not k.startswith("Mix/")}
        if self._teacher_episode_mask is not None:
            extras["log"]["Mix/teacher_rollout_fraction"] = self._teacher_episode_mask.float().mean()
            self._record_outcomes(dones, extras)
        super().process_env_step(obs, rewards, dones, extras)
        if self._episode_outcomes is not None and self.storage.step == self.storage.num_transitions_per_env:
            for index, controller in enumerate(("teacher", "student")):
                for suffix, counts in (("cumulative", self._episode_outcomes), ("rollout", self._rollout_outcomes)):
                    completed, successes, timeouts = counts[index].clone().unbind()
                    prefix = f"Mix/{controller}_{suffix}"
                    extras["log"][f"{prefix}_episodes"] = completed
                    extras["log"][f"{prefix}_successes"] = successes
                    extras["log"][f"{prefix}_timeouts"] = timeouts
                    if completed > 0:
                        extras["log"][f"{prefix}_success_rate"] = successes / completed
            self._rollout_outcomes.zero_()
        if self._teacher_episode_mask is not None:
            finished = dones.view(-1).bool()
            sampled = torch.rand_like(self._teacher_episode_mask.float()) < self.teacher_rollout_prob
            self._teacher_episode_mask = torch.where(finished, sampled, self._teacher_episode_mask)

    def _record_outcomes(self, dones: torch.Tensor, extras: dict) -> None:
        """Credit terminal outcomes to the controller that completed the episode."""
        if "successes" not in extras:
            return
        finished = dones.view(-1).bool()
        successes = extras["successes"].view(-1).bool()
        timeouts = extras.get("time_outs", torch.zeros_like(finished)).view(-1).bool()
        if self._episode_outcomes is None:
            self._episode_outcomes = torch.zeros((2, 3), dtype=torch.long, device=dones.device)
            self._rollout_outcomes = torch.zeros_like(self._episode_outcomes)
        for index, selected in enumerate((self._teacher_episode_mask, ~self._teacher_episode_mask)):
            completed = finished & selected
            counts = torch.stack((completed.sum(), (completed & successes).sum(), (completed & timeouts).sum()))
            self._episode_outcomes[index] += counts
            self._rollout_outcomes[index] += counts
