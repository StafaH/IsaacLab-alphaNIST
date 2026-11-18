# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Recurrent PPO with joint gaze supervision on RSL-RL's normalization branch.

The update and construction adapters follow RSL-RL b5eccc6. Keep rollout-frame
normalization, optimizer ordering, and distributed reductions aligned with that
revision. RND, symmetry augmentation, and adaptive learning rates are deliberately
outside the validated AlphaNIST recipe.
"""

from __future__ import annotations

import math

import torch
from isaaceye.learning.oracle_ppo import gaze_loss
from rsl_rl.algorithms import PPO
from rsl_rl.modules import commit_normalization, distributed_mean_var
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups, unpad_trajectories

from .storage import RecurrentRolloutStorage


class NistVisualPPO(PPO):
    """Memory-bounded recurrent PPO shared by all AlphaNIST camera variants."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("schedule", "adaptive") != "fixed":
            raise ValueError("Visual PPO requires a fixed learning rate.")
        if kwargs.get("rnd_cfg") is not None or kwargs.get("symmetry_cfg") is not None:
            raise ValueError("AlphaNIST visual PPO does not support RND or symmetry augmentation.")
        super().__init__(*args, **kwargs)

    def compute_auxiliary_loss(self, batch: RolloutStorage.Batch) -> tuple[torch.Tensor, dict[str, float]]:
        return self.actor.output_mean.new_zeros(()), {}

    def update(self) -> dict[str, float]:
        losses = self._update()
        # Recurrent padding varies with episode resets. Release unused training
        # allocations after update-local tensors have gone out of scope, before
        # Warp needs the shared GPU heap for the next rollout. Keep this policy
        # identical for learned-gaze and uniform-camera PPO.
        if torch.device(self.device).type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        return losses

    def _update(self) -> dict[str, float]:
        """Preserve the pinned PPO update while adding the gaze objective."""
        losses = dict(value=0.0, surrogate=0.0, entropy=0.0)
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        count = 0
        for batch in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    mean, var = distributed_mean_var(batch.advantages, self.is_multi_gpu, unbiased=True)
                    batch.advantages = (batch.advantages - mean) / (torch.sqrt(var) + 1e-8)
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            entropy = self.actor.output_entropy
            ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze())
            surrogate = -batch.advantages.squeeze() * ratio
            clipped = -batch.advantages.squeeze() * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.maximum(surrogate, clipped).mean()
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.maximum(
                    (values - batch.returns).square(), (value_clipped - batch.returns).square()
                ).mean()
            else:
                value_loss = (batch.returns - values).square().mean()
            auxiliary, metrics = self.compute_auxiliary_loss(batch)
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean() + auxiliary
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            losses["value"] += value_loss.item()
            losses["surrogate"] += surrogate_loss.item()
            losses["entropy"] += entropy.mean().item()
            for key, value in metrics.items():
                losses[key] = losses.get(key, 0.0) + value
            count += 1
        if not count:
            raise ValueError("PPO requires at least one minibatch.")
        losses = {key: value / count for key, value in losses.items()}
        if self.is_multi_gpu:
            values = torch.tensor(list(losses.values()), device=self.device)
            torch.distributed.all_reduce(values)
            values /= self.gpu_world_size
            losses = dict(zip(losses, values.tolist(), strict=True))
        commit_normalization((self.actor, self.critic), self.is_multi_gpu)
        self.storage.clear()
        return losses

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str) -> NistVisualPPO:
        """Inject bounded storage without patching the RSL-RL runner or factory."""
        alg_class = resolve_callable(cfg["algorithm"].pop("class_name"))
        actor_class = resolve_callable(cfg["actor"].pop("class_name"))
        critic_class = resolve_callable(cfg["critic"].pop("class_name"))
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
        if any("oracle" in groups for groups in cfg["obs_groups"].values()):
            raise ValueError("Oracle labels must remain excluded from model inputs.")
        if cfg["algorithm"].pop("share_cnn_encoders", False):
            raise ValueError("AlphaNIST uses separate visual actor and privileged critic encoders.")
        actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Actor Model: {actor}")
        print(f"Critic Model: {critic}")
        storage = RecurrentRolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)
        algorithm = alg_class(
            actor,
            critic,
            storage,
            device=device,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        actor.accumulate_normalization(obs)
        critic.accumulate_normalization(obs)
        commit_normalization((actor, critic), algorithm.is_multi_gpu)
        algorithm.compile(cfg.get("torch_compile_mode"))
        return algorithm


class NistOraclePPO(NistVisualPPO):
    """Add gaze supervision to the shared visual PPO update."""

    def __init__(self, *args, oracle_weight=1.0, oracle_std=1e-4, **kwargs):
        if not math.isfinite(oracle_weight) or oracle_weight < 0:
            raise ValueError("oracle_weight must be finite and nonnegative.")
        if not math.isfinite(oracle_std) or oracle_std <= 0:
            raise ValueError("oracle_std must be finite and positive.")
        super().__init__(*args, **kwargs)
        self.oracle_weight = oracle_weight
        self.oracle_std = oracle_std

    def compute_auxiliary_loss(self, batch: RolloutStorage.Batch) -> tuple[torch.Tensor, dict[str, float]]:
        labels = batch.observations["oracle"]
        if batch.masks is not None:
            labels = unpad_trajectories(labels, batch.masks)
        labels = labels.reshape(-1, 3)
        loss = gaze_loss(
            self.actor.output_mean[..., -2:].reshape(-1, 2).float(),
            self.actor.output_std[..., -2:].reshape(-1, 2).float(),
            labels,
            self.oracle_std,
        )
        return self.oracle_weight * loss, {
            "oracle": loss.detach().item(),
            "oracle_valid": (labels[:, 2] > 0.5).float().mean().item(),
        }
