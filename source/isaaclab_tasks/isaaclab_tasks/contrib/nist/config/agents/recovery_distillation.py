# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Experimental Factory recovery collection and stratified observation replay."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from rsl_rl.algorithms import Distillation
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from .mixed_rollout_distillation import MixedRolloutDistillation


class _StratifiedReplay:
    """Bounded CPU FIFO per (controller, reset cell, motion stage)."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buckets: dict[tuple[int, int, int], TensorDict] = {}

    def add(self, data: TensorDict, strata: torch.Tensor, limit: int) -> None:
        strata = strata.cpu()
        groups = strata.unique(dim=0)
        per_group = max(1, limit // len(groups))
        for group in groups:
            indices = (strata == group).all(-1).nonzero().flatten()
            indices = indices[torch.randperm(len(indices))[:per_group]].to(data.device)
            selected = data[indices].detach().to("cpu")
            # Only images are quantized; labels and proprioception retain float32 precision.
            selected = selected.apply(lambda x: x.half() if x.ndim >= 4 else x)
            key = tuple(group.tolist())
            previous = self.buckets.get(key)
            if previous is not None:
                selected = torch.cat((previous, selected), dim=0)
            self.buckets[key] = selected[-self.capacity :].clone()

    def sample(self, count: int, device: str) -> TensorDict:
        keys = list(self.buckets)
        sources = sorted({key[0] for key in keys})
        selections: dict[tuple[int, int, int], list[int]] = {}
        for _ in range(count):
            source = sources[torch.randint(len(sources), ()).item()]
            cells = sorted({key[1] for key in keys if key[0] == source})
            cell = cells[torch.randint(len(cells), ()).item()]
            stages = [key for key in keys if key[:2] == (source, cell)]
            key = stages[torch.randint(len(stages), ()).item()]
            selections.setdefault(key, []).append(torch.randint(len(self.buckets[key]), ()).item())
        batch = torch.cat([self.buckets[key][indices] for key, indices in selections.items()], dim=0)
        return batch.to(device).apply(lambda x: x.float() if x.dtype == torch.float16 else x)

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self.buckets.values())


class RecoveryDistillation(MixedRolloutDistillation):
    """Optional within-episode teacher recovery and balanced replay for feedforward Factory students.

    Geometry is used only to stratify training data, never as student input. A recovery
    episode alternates student steps then teacher steps. Its outcomes are logged as
    assisted, rather than credited as independent student or teacher successes.
    """

    def __init__(
        self,
        *args,
        recovery_student_steps: int = 8,
        recovery_teacher_steps: int = 0,
        replay_fraction: float = 0.0,
        replay_capacity_per_stratum: int = 128,
        replay_insert_per_rollout: int = 256,
        **kwargs,
    ) -> None:
        if recovery_student_steps < 1 or recovery_teacher_steps < 0:
            raise ValueError("Recovery needs positive student steps and nonnegative teacher steps.")
        if not 0.0 <= replay_fraction < 1.0 or replay_capacity_per_stratum < 1 or replay_insert_per_rollout < 1:
            raise ValueError("Replay requires fraction in [0, 1) and positive capacity/insertion count.")
        super().__init__(*args, **kwargs)
        if getattr(self.student, "is_recurrent", False):
            raise ValueError("RecoveryDistillation supports feedforward students only.")
        self.recovery_student_steps = recovery_student_steps
        self.recovery_teacher_steps = recovery_teacher_steps
        self.replay_fraction = replay_fraction
        self.replay_insert_per_rollout = replay_insert_per_rollout
        self.replay = _StratifiedReplay(replay_capacity_per_stratum)
        self._env = None
        self._age: torch.Tensor | None = None
        self._strata: list[torch.Tensor] = []
        self._prediction_errors: list[torch.Tensor] = []
        self._student_keys = list(self.student.obs_groups) + list(getattr(self.student, "encoded_obs_groups", ()))

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> RecoveryDistillation:
        """Bind Factory reset/geometry metadata without changing policy observations."""
        algorithm = Distillation.construct_algorithm(obs, env, cfg, device)
        algorithm._env = env.unwrapped
        return algorithm

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Label current observations before applying the selected controller."""
        if self._age is None:
            self._age = torch.zeros(obs.batch_size[0], dtype=torch.long, device=self.device)
        if self.recovery_teacher_steps:
            period = self.recovery_student_steps + self.recovery_teacher_steps
            self._teacher_episode_mask = self._age.remainder(period) >= self.recovery_student_steps
        actions = super().act(obs)
        with torch.no_grad():
            prediction = self.student(obs)
            error = (prediction - self.transition.privileged_actions).square().mean(-1)
            self._prediction_errors.append(
                torch.stack((error, self._age.float(), self._teacher_episode_mask.float()), -1)
            )
            if self.replay_fraction:
                resets = self._env.event_manager.get_term_cfg("reset_strategies").func
                progress_cfg = self._env.termination_manager.get_term_cfg("progress_context")
                progress = progress_cfg.func
                progress(self._env, **progress_cfg.params)
                near = (progress.xy_distance < 0.03) & (progress.z_distance.abs() < 0.06)
                near &= progress.euler_xy_diff < torch.pi / 12
                stage = torch.where(near, 2, 1)
                stage = torch.where(self._age < 16, 0, stage)
                self._strata.append(
                    torch.stack((self._teacher_episode_mask.long(), resets.sampled_cells.clone(), stage), -1)
                )
        return actions

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        """Advance segment age and keep assisted outcome attribution explicit."""
        super().process_env_step(obs, rewards, dones, extras)
        if self.recovery_teacher_steps:
            for key in list(extras["log"]):
                if key.startswith("Mix/teacher_") and "rollout_fraction" not in key:
                    del extras["log"][key]
                elif key.startswith("Mix/student_"):
                    extras["log"][key.replace("Mix/student_", "Mix/assisted_")] = extras["log"].pop(key)
        self._age = torch.where(dones.flatten().bool(), 0, self._age + 1)

    def _record_outcomes(self, dones: torch.Tensor, extras: dict) -> None:
        if not self.recovery_teacher_steps:
            super()._record_outcomes(dones, extras)
            return
        selected = self._teacher_episode_mask
        try:
            # Parent's student bucket is relabeled "assisted" before logging.
            self._teacher_episode_mask = torch.zeros_like(selected)
            super()._record_outcomes(dones, extras)
        finally:
            self._teacher_episode_mask = selected

    def update(self) -> dict:
        """Replace part of each existing minibatch with replay, preserving update count."""
        errors = torch.cat(self._prediction_errors)
        self._prediction_errors.clear()
        metrics = {"pre_update_mse": errors[:, 0].mean().item()}
        for name, mask in (
            ("early", errors[:, 1] < 16),
            ("later", errors[:, 1] >= 16),
            ("teacher", errors[:, 2] > 0),
            ("student", errors[:, 2] == 0),
        ):
            if mask.any():
                metrics[f"pre_update_{name}_mse"] = errors[mask, 0].mean().item()
        generator = self.storage.generator
        if self.replay_fraction:
            data = self.storage.observations.select(*self._student_keys).flatten(0, 1)
            data = data.clone(False)
            data["_target"] = self.storage.privileged_actions.flatten(0, 1)
            strata = torch.stack(self._strata).flatten(0, 1)
            if (strata[:, 1] < 0).any():
                raise RuntimeError("Replay requires initialized Factory reset cells.")
            self.replay.add(data, strata, self.replay_insert_per_rollout)
            self._strata.clear()

            def replay_generator():
                for batch in generator():
                    count = round(len(batch.observations) * self.replay_fraction)
                    sampled = self.replay.sample(count, self.device)
                    indices = torch.randperm(len(batch.observations), device=self.device)[:count]
                    mixed = copy.copy(batch)
                    mixed.observations = batch.observations.clone(False)
                    for key in self._student_keys:
                        mixed.observations[key] = batch.observations[key].clone()
                        mixed.observations[key][indices] = sampled[key]
                    mixed.privileged_actions = batch.privileged_actions.clone()
                    mixed.privileged_actions[indices] = sampled["_target"]
                    yield mixed

            if round(self.storage.num_envs * self.replay_fraction) < 1:
                raise ValueError("Replay fraction selects zero samples per batch.")
            self.storage.generator = replay_generator
        try:
            losses = super().update()
        finally:
            self.storage.generator = generator
        losses.update(metrics)
        if self.recovery_teacher_steps:
            losses.pop("teacher_episode_probability", None)
            losses["recovery_student_steps"] = float(self.recovery_student_steps)
            losses["recovery_teacher_steps"] = float(self.recovery_teacher_steps)
        losses["replay_samples"] = float(len(self.replay))
        losses["replay_strata"] = float(len(self.replay.buckets))
        return losses

    def save_replay(self, path: str | Path) -> None:
        """Save replay separately from deployable checkpoints at training-block boundaries."""
        if self.replay_fraction:
            torch.save({"capacity": self.replay.capacity, "buckets": self.replay.buckets}, path)

    def load_replay(self, path: str | Path) -> None:
        """Restore replay for a resumed training block, requiring matching capacity."""
        if self.replay_fraction and Path(path).is_file():
            data = torch.load(path, map_location="cpu", weights_only=False)
            if data["capacity"] != self.replay.capacity:
                raise ValueError("Replay capacity differs from saved state.")
            self.replay.buckets = data["buckets"]
