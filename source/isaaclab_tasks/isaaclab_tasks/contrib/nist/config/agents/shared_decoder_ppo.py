# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Concurrent on-policy PPO for state and visual paths sharing an action decoder."""

from __future__ import annotations

import math

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import commit_normalization
from tensordict import TensorDict

from .shared_decoder_models import POLICY_BRANCH, SharedDecoderActor, SharedDecoderCritic

STATE_LATENT_TARGET = "shared_decoder_target"
"""Training-only observation: detached state embedding captured by the behavior policy."""


class SharedDecoderPPO(PPO):
    """Train both paths on their own trajectories, with optional visual alignment.

    Routing and frozen rollout-time state targets are stored as training-only
    observation fields, so the standard RSL-RL storage retains them through shuffling.
    Path selection changes only at episode boundaries. Recurrent models, RND, and
    symmetry augmentation are intentionally unsupported by this initial algorithm.
    """

    def __init__(
        self,
        *args,
        state_rollout_prob: float = 0.5,
        state_rollout_prob_final: float = 0.0,
        schedule_start: int = 5000,
        schedule_end: int = 35000,
        alignment_coef: float = 0.1,
        alignment_decay: bool = True,
        state_rollout_prob_floor: float | None = None,
        **kwargs,
    ) -> None:
        """Configure episode mixing and cosine decay to visual-only PPO.

        Args:
            *args: Arguments forwarded to RSL-RL PPO.
            state_rollout_prob: Initial probability of state-controlled episodes.
            state_rollout_prob_final: Final probability of state-controlled episodes.
            schedule_start: Completed updates before decay begins.
            schedule_end: Completed updates at which decay finishes.
            alignment_coef: Initial mean squared latent alignment weight.
            alignment_decay: Whether to decay alignment along with the state rollout schedule.
            state_rollout_prob_floor: Optional lower bound on the scheduled state probability. Unlike
                ``state_rollout_prob_final``, this clamps the original curve without changing its earlier values.
            **kwargs: Keyword arguments forwarded to RSL-RL PPO.
        """
        if not 0 <= state_rollout_prob_final <= state_rollout_prob <= 1:
            raise ValueError("State rollout probabilities must satisfy 0 <= final <= initial <= 1.")
        if state_rollout_prob_floor is not None and not 0 <= state_rollout_prob_floor <= state_rollout_prob:
            raise ValueError("State rollout probability floor must lie between zero and the initial probability.")
        if not 0 <= schedule_start < schedule_end or not math.isfinite(alignment_coef) or alignment_coef < 0:
            raise ValueError("Invalid schedule bounds or negative alignment coefficient.")
        super().__init__(*args, **kwargs)
        if self.actor.is_recurrent or self.critic.is_recurrent or self.rnd or self.symmetry:
            raise ValueError("SharedDecoderPPO supports feed-forward models without RND or symmetry augmentation.")
        if not isinstance(self.actor, SharedDecoderActor) or not isinstance(self.critic, SharedDecoderCritic):
            raise TypeError("SharedDecoderPPO requires SharedDecoderActor and SharedDecoderCritic.")
        self.state_rollout_prob_initial = state_rollout_prob
        self.state_rollout_prob_final = state_rollout_prob_final
        self.schedule_start = schedule_start
        self.schedule_end = schedule_end
        self.alignment_coef = alignment_coef
        self.alignment_decay = alignment_decay
        self.state_rollout_prob_floor = state_rollout_prob_floor
        self.schedule_updates = 0
        self._state_episode_mask: torch.Tensor | None = None
        self._episode_counts = torch.zeros(2, 3, device=self.device)

    @property
    def schedule_weight(self) -> float:
        """Remaining cosine weight of state guidance."""
        progress = (self.schedule_updates - self.schedule_start) / (self.schedule_end - self.schedule_start)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    @property
    def state_rollout_prob(self) -> float:
        """Current probability used when starting new episodes."""
        probability = self.state_rollout_prob_final + self.schedule_weight * (
            self.state_rollout_prob_initial - self.state_rollout_prob_final
        )
        if self.state_rollout_prob_floor is not None:
            return max(probability, self.state_rollout_prob_floor)
        return probability

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample from the selected path and retain its actual behavior likelihood."""
        if self._state_episode_mask is None:
            self._state_episode_mask = torch.rand(obs.batch_size[0], device=self.device) < self.state_rollout_prob
        routed_obs = self._with_branch(obs)
        actions = super().act(routed_obs)
        # Rollout parameters and normalization are fixed, giving a stable target for all PPO epochs.
        self.transition.observations[STATE_LATENT_TARGET] = self._raw_actor.state_latent.detach()
        return actions

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        """Record the generating path and resample controllers only for finished episodes."""
        finished = dones.view(-1).bool()
        successes = extras.get("successes", torch.zeros_like(finished)).view(-1).float()
        for branch in range(2):
            selected = finished & (self._state_episode_mask == bool(branch))
            self._episode_counts[branch, 0] += selected.sum()
            self._episode_counts[branch, 1] += (selected * successes).sum()
            self._episode_counts[branch, 2] += (self._state_episode_mask == bool(branch)).sum()
        # Prefer terminal observations when available; otherwise retain the base PPO timeout convention.
        if "final_obs" in extras and "time_outs" in extras and finished.any():
            terminal_obs = TensorDict(extras["final_obs"], batch_size=obs.batch_size, device=self.device)
            terminal_values = self.critic(self._with_branch(terminal_obs)).detach().squeeze(-1)
            rewards = rewards + self.gamma * terminal_values * extras["time_outs"].view(-1).to(self.device)
            extras = {key: value for key, value in extras.items() if key != "time_outs"}
        super().process_env_step(obs, rewards, dones, extras)
        sampled = torch.rand(finished.shape, device=self.device) < self.state_rollout_prob
        self._state_episode_mask = torch.where(finished, sampled, self._state_episode_mask)

    def compute_returns(self, obs: TensorDict) -> None:
        """Compute GAE along each generating policy's trajectories and normalize by path."""
        normalize_per_batch = self.normalize_advantage_per_mini_batch
        self.normalize_advantage_per_mini_batch = True
        try:
            super().compute_returns(self._with_branch(obs))
        finally:
            self.normalize_advantage_per_mini_batch = normalize_per_batch
        if not normalize_per_batch:
            self.storage.advantages = self._normalize_advantages(
                self.storage.advantages, self.storage.observations[POLICY_BRANCH]
            )

    def update(self) -> dict[str, float]:
        """Optimize branch-balanced PPO and optional one-way latent alignment."""
        metrics = torch.zeros(9, device=self.device)
        alignment_weight = self.alignment_coef * (self.schedule_weight if self.alignment_decay else 1.0)
        state_weight = self.state_rollout_prob / max(self.state_rollout_prob_initial, 1e-8)
        branch_weights = torch.tensor([1.0, state_weight], device=self.device)
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            obs = batch.observations
            branch = obs[POLICY_BRANCH]
            advantages = batch.advantages
            if self.normalize_advantage_per_mini_batch:
                advantages = self._normalize_advantages(advantages, branch)
            self.actor(obs, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(obs)
            entropy = self.actor.output_entropy
            with torch.no_grad():
                kl = self.actor.get_kl_divergence(batch.old_distribution_params, self.actor.output_distribution_params)
                kl_stats = self._branch_statistics(kl, branch)
                kl_means = kl_stats[:, 0] / kl_stats[:, 2].clamp_min(1)
                self._adapt_learning_rate(kl_means.max())

            ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
            surrogate = torch.maximum(
                -advantages.squeeze(-1) * ratio,
                -advantages.squeeze(-1) * ratio.clamp(1 - self.clip_param, 1 + self.clip_param),
            )
            value_errors = (values - batch.returns).square()
            if self.use_clipped_value_loss:
                clipped_values = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_errors = torch.maximum(value_errors, (clipped_values - batch.returns).square())

            counts = kl_stats[:, 2]
            weights = branch_weights * (counts > 0)
            weights = weights / weights.sum().clamp_min(1e-8)
            surrogate_by_branch = self._branch_losses(surrogate, branch, counts)
            value_by_branch = self._branch_losses(value_errors, branch, counts)
            entropy_by_branch = self._branch_losses(entropy, branch, counts)
            policy_loss = (weights * surrogate_by_branch).sum()
            value_loss = (weights * value_by_branch).sum()
            entropy_loss = (weights * entropy_by_branch).sum()
            alignment = (self._raw_actor.visual_latent - obs[STATE_LATENT_TARGET]).square().mean()
            loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_loss
            if alignment_weight:
                loss = loss + alignment_weight * alignment

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            metrics += torch.stack(
                (
                    value_loss.detach(),
                    policy_loss.detach(),
                    entropy_loss.detach(),
                    alignment.detach(),
                    kl_means[0],
                    kl_means[1],
                    surrogate_by_branch[0].detach(),
                    surrogate_by_branch[1].detach(),
                    (ratio.detach() - 1).abs().gt(self.clip_param).float().mean(),
                )
            )

        metrics /= self.num_learning_epochs * self.num_mini_batches
        counts = self._episode_counts.clone()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(metrics)
            metrics /= self.gpu_world_size
            torch.distributed.all_reduce(counts)
        names = [
            "value",
            "surrogate",
            "entropy",
            "latent_alignment",
            "visual_kl",
            "state_kl",
            "visual_surrogate",
            "state_surrogate",
            "clip_fraction",
        ]
        result = dict(zip(names, metrics.tolist(), strict=True))
        for branch, name in enumerate(("visual", "state")):
            result[f"{name}_episodes"] = counts[branch, 0].item()
            if counts[branch, 0] > 0:
                result[f"{name}_success_rate"] = (counts[branch, 1] / counts[branch, 0]).item()
        result["state_rollout_fraction"] = (counts[1, 2] / counts[:, 2].sum().clamp_min(1)).item()
        result["state_rollout_probability"] = self.state_rollout_prob
        result["alignment_weight"] = alignment_weight
        result["state_loss_weight"] = state_weight
        commit_normalization((self.actor, self.critic), self.is_multi_gpu)
        self.storage.clear()
        self._episode_counts.zero_()
        self.schedule_updates += 1
        return result

    def save(self) -> dict:
        """Save schedule progress along with model and optimizer state."""
        saved = super().save()
        saved["shared_decoder_schedule_updates"] = self.schedule_updates
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Restore schedule progress when resuming training iterations."""
        resume = super().load(loaded_dict, load_cfg, strict)
        if resume:
            self.schedule_updates = int(loaded_dict["shared_decoder_schedule_updates"])
        return resume

    def compile(self, mode: str | None = None) -> None:
        """Keep cached modality embeddings eager in this initial implementation."""
        if mode is not None:
            raise ValueError("SharedDecoderPPO does not yet support torch_compile_mode.")

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> SharedDecoderPPO:
        """Add route and latent-target fields to the standard PPO rollout storage."""
        obs = obs.copy()
        obs[POLICY_BRANCH] = torch.zeros(env.num_envs, 1, dtype=torch.bool, device=device)
        obs[STATE_LATENT_TARGET] = torch.zeros(env.num_envs, cfg["actor"]["latent_dim"], device=device)
        return PPO.construct_algorithm(obs, env, cfg, device)

    def _with_branch(self, obs: TensorDict) -> TensorDict:
        routed = obs.copy()
        routed[POLICY_BRANCH] = self._state_episode_mask.unsqueeze(-1)
        return routed

    def _branch_statistics(self, values: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        values = values.detach().reshape(-1)
        branch = branch.reshape(-1).bool()
        stats = torch.stack(
            [
                torch.stack(
                    (
                        (values * (branch == state)).sum(),
                        (values.square() * (branch == state)).sum(),
                        (branch == state).sum(),
                    )
                )
                for state in (False, True)
            ]
        )
        if self.is_multi_gpu:
            torch.distributed.all_reduce(stats)
        return stats

    def _normalize_advantages(self, advantages: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        stats = self._branch_statistics(advantages, branch)
        count = stats[:, 2].clamp_min(1)
        mean = stats[:, 0] / count
        variance = ((stats[:, 1] - stats[:, 0].square() / count) / (count - 1).clamp_min(1)).clamp_min(0)
        indices = branch.long()
        return (advantages - mean[indices]) / (variance[indices].sqrt() + 1e-8)

    def _branch_losses(self, values: torch.Tensor, branch: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        values = values.reshape(-1)
        branch = branch.reshape(-1).bool()
        return torch.stack([(values * (branch == state)).sum() for state in (False, True)]) * (
            self.gpu_world_size / counts.clamp_min(1)
        )

    def _adapt_learning_rate(self, max_kl: torch.Tensor) -> None:
        if self.schedule != "adaptive" or self.desired_kl is None:
            return
        if max_kl > 2 * self.desired_kl:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif 0 < max_kl < self.desired_kl / 2:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
