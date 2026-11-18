# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Recurrent motor imitation with the same learned camera supervision as PPO."""

from __future__ import annotations

import math

import torch
from isaaceye.learning.oracle_ppo import gaze_loss
from rsl_rl.algorithms import Distillation
from rsl_rl.env import VecEnv
from rsl_rl.modules import commit_normalization
from rsl_rl.utils import resolve_callable, resolve_obs_groups, unpad_trajectories
from tensordict import TensorDict

from .storage import RecurrentRolloutStorage as RolloutStorage


class NistOracleDistillation(Distillation):
    """Imitate eight teacher motor actions and supervise two executed gaze actions.

    Recurrent minibatches share PPO's episode splitting and padding. Reward terms
    remain available for evaluation but do not enter this supervised objective.
    """

    def __init__(self, *args, num_mini_batches=4, oracle_weight=1.0, oracle_std=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        if self.gradient_length != self.storage.num_transitions_per_env:
            raise ValueError("BPTT length must equal the complete rollout length.")
        if num_mini_batches < 1 or self.storage.num_envs % num_mini_batches:
            raise ValueError("Environment count must be divisible by num_mini_batches.")
        if not math.isfinite(oracle_weight) or oracle_weight < 0:
            raise ValueError("oracle_weight must be finite and nonnegative.")
        if not math.isfinite(oracle_std) or oracle_std <= 0:
            raise ValueError("oracle_std must be finite and positive.")
        self.num_mini_batches = num_mini_batches
        self.oracle_weight = oracle_weight
        self.oracle_std = oracle_std

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Collect student motor means and sampled gaze, with pre-action teacher labels."""
        self.transition.hidden_states = (self.student.get_hidden_state(), None)
        sampled = self.student(obs, stochastic_output=True).detach()
        actions = torch.cat((self.student.output_mean[..., :8], sampled[..., 8:]), dim=-1).detach()
        motor_labels = self.teacher(obs).detach()
        if motor_labels.shape[-1] != 8 or actions.shape[-1] != 10:
            raise ValueError("Expected an eight-action teacher and ten-action visual student.")
        self.transition.actions = actions
        self.transition.privileged_actions = torch.cat((motor_labels, obs["oracle"][..., :2]), dim=-1)
        self.transition.observations = obs
        return actions

    def update(self) -> dict[str, float]:
        """Optimize full recurrent sequences without propagating across episode resets."""
        if self.storage.step != self.gradient_length:
            raise ValueError("A complete rollout is required before recurrent distillation.")
        self.num_updates += 1
        losses = {"behavior": 0.0, "oracle": 0.0, "oracle_valid": 0.0}
        batches = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        count = 0
        for batch in batches:
            self.student(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            mean = self.student.output_mean
            behavior = self.loss_fn(mean[..., :8].float(), batch.privileged_actions[..., :8].float())
            labels = unpad_trajectories(batch.observations["oracle"], batch.masks).reshape(-1, 3)
            oracle = gaze_loss(
                mean[..., -2:].reshape(-1, 2).float(),
                self.student.output_std[..., -2:].reshape(-1, 2).float(),
                labels,
                self.oracle_std,
            )
            loss = behavior + self.oracle_weight * oracle
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            if self.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
            self.optimizer.step()
            losses["behavior"] += behavior.detach().item()
            losses["oracle"] += oracle.detach().item()
            losses["oracle_valid"] += (labels[:, 2] > 0.5).float().mean().item()
            count += 1
        self.storage.clear()
        self.student.detach_hidden_state()
        commit_normalization((self.student,), self.is_multi_gpu)
        values = torch.tensor(list(losses.values()), device=self.device) / count
        if self.is_multi_gpu:
            torch.distributed.all_reduce(values)
            values /= self.gpu_world_size
        return dict(zip(losses, values.tolist(), strict=True))

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> NistOracleDistillation:
        """Keep the pretrained teacher's eight-output interface and privileged inputs."""
        if env.num_actions != 10:
            raise ValueError("Oracle distillation requires the learned-gaze task.")
        alg_class = resolve_callable(cfg["algorithm"].pop("class_name"))
        student_class = resolve_callable(cfg["student"].pop("class_name"))
        teacher_class = resolve_callable(cfg["teacher"].pop("class_name"))
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["student", "teacher"])
        if any("oracle" in groups for groups in cfg["obs_groups"].values()):
            raise ValueError("Oracle labels must remain excluded from model inputs.")
        for extension in ("rnd_cfg", "symmetry_cfg"):
            if cfg["algorithm"].get(extension) is not None:
                raise ValueError(f"Oracle distillation does not support {extension}.")
            cfg["algorithm"][extension] = None
        student = student_class(obs, cfg["obs_groups"], "student", 10, **cfg["student"]).to(device)
        teacher = teacher_class(obs, cfg["obs_groups"], "teacher", 8, **cfg["teacher"]).to(device)
        teacher.requires_grad_(False)
        print(f"Student Model: {student}")
        print(f"Teacher Model: {teacher}")
        storage = RolloutStorage("distillation", env.num_envs, cfg["num_steps_per_env"], obs, [10], device)
        algorithm = alg_class(
            student,
            teacher,
            storage,
            device=device,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        student.accumulate_normalization(obs)
        commit_normalization((student,), algorithm.is_multi_gpu)
        algorithm.compile(cfg.get("torch_compile_mode"))
        return algorithm
