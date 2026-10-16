# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Distillation with an optional teacher-driven fraction of rollout episodes."""

from __future__ import annotations

import math

import torch
from rsl_rl.algorithms import Distillation
from tensordict import TensorDict


class MixedRolloutDistillation(Distillation):
    """Collect student labels on both student-driven and teacher-driven episodes."""

    def __init__(
        self,
        *args,
        teacher_rollout_prob: float = 0.0,
        teacher_rollout_prob_final: float | None = None,
        teacher_rollout_decay_start: int = 5000,
        teacher_rollout_decay_end: int = 35000,
        **kwargs,
    ) -> None:
        if not 0.0 <= teacher_rollout_prob <= 1.0:
            raise ValueError("teacher_rollout_prob must be in [0, 1].")
        if teacher_rollout_prob_final is not None and not 0.0 <= teacher_rollout_prob_final <= teacher_rollout_prob:
            raise ValueError("teacher_rollout_prob_final must be between zero and teacher_rollout_prob.")
        if not 0 <= teacher_rollout_decay_start < teacher_rollout_decay_end:
            raise ValueError("Teacher rollout decay requires 0 <= start < end.")
        super().__init__(*args, **kwargs)
        self.teacher_rollout_prob = teacher_rollout_prob
        self._teacher_rollout_prob_initial = teacher_rollout_prob
        self.teacher_rollout_prob_final = teacher_rollout_prob_final
        self.teacher_rollout_decay_start = teacher_rollout_decay_start
        self.teacher_rollout_decay_end = teacher_rollout_decay_end
        self.teacher_rollout_schedule_updates = 0
        self.teacher_rollout_schedule_paused = False
        self._teacher_episode_mask: torch.Tensor | None = None
        self._episode_outcomes: torch.Tensor | None = None
        self._rollout_outcomes: torch.Tensor | None = None

    def _update_teacher_probability(self) -> None:
        if self.teacher_rollout_prob_final is None:
            return
        progress = (self.teacher_rollout_schedule_updates - self.teacher_rollout_decay_start) / (
            self.teacher_rollout_decay_end - self.teacher_rollout_decay_start
        )
        weight = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        self.teacher_rollout_prob = self.teacher_rollout_prob_final + weight * (
            self._teacher_rollout_prob_initial - self.teacher_rollout_prob_final
        )

    def update(self) -> dict:
        """Advance the cosine schedule after an update; ongoing episodes keep their controller."""
        probability = self.teacher_rollout_prob
        losses = super().update()
        if not self.teacher_rollout_schedule_paused:
            self.teacher_rollout_schedule_updates += 1
        self._update_teacher_probability()
        losses["teacher_episode_probability"] = probability
        losses["teacher_schedule_paused"] = float(self.teacher_rollout_schedule_paused)
        return losses

    def save(self) -> dict:
        """Save curriculum progress alongside the model and optimizer state."""
        checkpoint = super().save()
        checkpoint["teacher_rollout_schedule"] = {
            "updates": self.teacher_rollout_schedule_updates,
            "paused": self.teacher_rollout_schedule_paused,
        }
        return checkpoint

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Restore the schedule only when resuming iterations, including legacy checkpoints."""
        resume = super().load(loaded_dict, load_cfg, strict)
        if resume:
            state = loaded_dict.get("teacher_rollout_schedule", {})
            self.teacher_rollout_schedule_updates = int(state.get("updates", int(loaded_dict["iter"]) + 1))
            self.teacher_rollout_schedule_paused = bool(state.get("paused", False))
            self._update_teacher_probability()
        return resume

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
