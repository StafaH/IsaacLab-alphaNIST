# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Concurrent on-policy PPO for state and visual paths sharing an action decoder."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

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
        debug_numerics_dir: str | None = None,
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
            debug_numerics_dir: Enable diagnostic checks and save the first invalid samples here. Disabled by default;
                diagnostic runs synchronize CUDA at each check and should not be used for throughput comparisons.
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
        self.debug_numerics_dir = None if debug_numerics_dir is None else Path(debug_numerics_dir)
        self._debug_context: dict[str, torch.Tensor] = {}
        self._debug_phase = "initialization"
        self._debug_minibatch = -1
        if self.debug_numerics_dir is not None:
            self.debug_numerics_dir.mkdir(parents=True, exist_ok=True)
            logging.getLogger(__name__).warning("ALPHANIST_NUMERICS_ENABLED snapshots=%s", self.debug_numerics_dir)
            for owner, model in (("actor", self.actor), ("critic", self.critic)):
                for name, module in model.named_modules():
                    if not any(module.children()):
                        label = f"{owner}.{name}"
                        module.register_forward_pre_hook(
                            lambda module, inputs, label=label: self._check_finite(
                                f"forward_input.{label}",
                                {str(i): value for i, value in enumerate(inputs) if isinstance(value, torch.Tensor)},
                            )
                        )
                        module.register_forward_hook(
                            lambda module, inputs, output, label=label: self._check_finite(
                                f"forward_output.{label}",
                                {"output": output} if isinstance(output, torch.Tensor) else {},
                            )
                        )
                        module.register_full_backward_hook(
                            lambda module, inputs, outputs, label=label: self._check_finite(
                                f"backward.{label}",
                                {
                                    **{f"input_{i}": value for i, value in enumerate(inputs) if value is not None},
                                    **{f"output_{i}": value for i, value in enumerate(outputs) if value is not None},
                                },
                            )
                        )
            self._check_finite(
                "initial_parameters",
                dict(self.actor.named_parameters())
                | {f"critic.{name}": value for name, value in self.critic.named_parameters()},
            )

    @torch.no_grad()
    def _check_finite(self, stage: str, tensors: dict[str, torch.Tensor]) -> None:
        """Fail at the first invalid boundary; retain at most eight matching examples, without repairing values."""
        if not tensors:
            return
        names, values = zip(*tensors.items(), strict=True)
        finite = torch.stack([value.isfinite().all() for value in values])
        if finite.all().item():
            return
        invalid = [name for name, valid in zip(names, finite.tolist(), strict=True) if not valid]
        batch_size = next(iter(self._debug_context.values())).shape[0] if self._debug_context else 0
        rows = None
        details = {}
        for name in invalid:
            value = tensors[name]
            indices = (~value.isfinite()).nonzero()[:8]
            details[name] = {"shape": list(value.shape), "dtype": str(value.dtype), "indices": indices.cpu().tolist()}
            if rows is None and value.ndim > 0 and value.shape[0] == batch_size:
                rows = indices[:, 0].unique()[:8]
        rank = int(os.environ.get("RANK", "0"))
        path = self.debug_numerics_dir / f"first-nonfinite-rank{rank}.pt"
        report = {
            "workflow": os.environ.get("ISAACLAB_WORKFLOW_ID"),
            "rank": rank,
            "iteration": self.schedule_updates,
            "rollout_step": self.storage.step,
            "environment_step": self.schedule_updates * self.storage.num_transitions_per_env + self.storage.step,
            "minibatch": self._debug_minibatch,
            "phase": self._debug_phase,
            "stage": stage,
            "invalid": details,
            "sample_rows": None if rows is None else rows.cpu().tolist(),
            "snapshot": str(path),
        }
        logging.getLogger(__name__).error("ALPHANIST_FIRST_NONFINITE %s", json.dumps(report))
        snapshot = {}
        for name, value in self._debug_context.items():
            selected = value[rows] if rows is not None and value.shape[0] == batch_size else value[:8]
            snapshot[name] = selected.detach().cpu()
        boundary = {}
        for name in invalid:
            value = tensors[name]
            if value.ndim > 0:
                value = value[rows] if rows is not None and value.shape[0] == batch_size else value[:8]
            boundary[name] = value.detach().cpu()
        torch.save({"report": report, "samples": snapshot, "invalid_tensors": boundary}, path)
        raise FloatingPointError(f"{stage}: nonfinite {invalid}; diagnostic snapshot: {path}")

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
        if self.debug_numerics_dir is not None:
            self._debug_phase = "rollout"
            self._debug_minibatch = -1
            self._debug_context = dict(obs.items())
            self._check_finite("rollout_observations", self._debug_context)
        if self._state_episode_mask is None:
            self._state_episode_mask = torch.rand(obs.batch_size[0], device=self.device) < self.state_rollout_prob
        routed_obs = self._with_branch(obs)
        actions = super().act(routed_obs)
        if self.debug_numerics_dir is not None:
            self._check_finite("rollout_targets", {"state_latent": self._raw_actor.state_latent, "actions": actions})
        # Rollout parameters and normalization are fixed, giving a stable target for all PPO epochs.
        self.transition.observations[STATE_LATENT_TARGET] = self._raw_actor.state_latent.detach()
        return actions

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        """Record the generating path and resample controllers only for finished episodes."""
        if self.debug_numerics_dir is not None:
            self._debug_phase = "environment_step"
            self._debug_context = dict(obs.items()) | {"rewards": rewards, "dones": dones}
            self._check_finite("autoreset_observations_and_raw_rewards", self._debug_context)
        finished = dones.view(-1).bool()
        successes = extras.get("successes", torch.zeros_like(finished)).view(-1).float()
        for branch in range(2):
            selected = finished & (self._state_episode_mask == bool(branch))
            self._episode_counts[branch, 0] += selected.sum()
            self._episode_counts[branch, 1] += (selected * successes).sum()
            self._episode_counts[branch, 2] += (self._state_episode_mask == bool(branch)).sum()
        # Prefer terminal observations when available; otherwise retain the base PPO timeout convention.
        if "final_obs" in extras and "time_outs" in extras:
            timeouts = extras["time_outs"].view(-1).to(self.device).bool() & finished
            if timeouts.any():
                terminal_obs = TensorDict(extras["final_obs"], batch_size=obs.batch_size, device=self.device)
                routed_terminal_obs = self._with_branch(terminal_obs)[timeouts]
                if self.debug_numerics_dir is not None:
                    self._debug_phase = "timeout_bootstrap"
                    self._debug_context = {key: value[timeouts] for key, value in self._debug_context.items()}
                    self._debug_context.update(
                        {f"terminal.{key}": value for key, value in terminal_obs[timeouts].items()}
                    )
                    self._debug_context["time_outs"] = timeouts[timeouts]
                    self._debug_context["timeout_env_ids"] = timeouts.nonzero().flatten()
                # Failed physics states may contain NaNs. Only truncated episodes have a terminal value.
                terminal_values = self.critic(routed_terminal_obs).detach().squeeze(-1)
                rewards = rewards.clone()
                rewards[timeouts] += self.gamma * terminal_values
                if self.debug_numerics_dir is not None:
                    self._debug_context["terminal_values"] = terminal_values
                    self._check_finite("bootstrapped_rewards", {"rewards": rewards[timeouts]})
            extras = {key: value for key, value in extras.items() if key != "time_outs"}
        super().process_env_step(obs, rewards, dones, extras)
        sampled = torch.rand(finished.shape, device=self.device) < self.state_rollout_prob
        self._state_episode_mask = torch.where(finished, sampled, self._state_episode_mask)

    def compute_returns(self, obs: TensorDict) -> None:
        """Compute GAE along each generating policy's trajectories and normalize by path."""
        if self.debug_numerics_dir is not None:
            self._debug_phase = "returns"
            self._debug_context = dict(obs.items())
            self._check_finite("return_observations", self._debug_context)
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
        if self.debug_numerics_dir is not None:
            self._check_finite(
                "returns_and_advantages", {"returns": self.storage.returns, "advantages": self.storage.advantages}
            )

    def update(self) -> dict[str, float]:
        """Optimize branch-balanced PPO and optional one-way latent alignment."""
        metrics = torch.zeros(9, device=self.device)
        alignment_weight = self.alignment_coef * (self.schedule_weight if self.alignment_decay else 1.0)
        state_weight = self.state_rollout_prob / max(self.state_rollout_prob_initial, 1e-8)
        branch_weights = torch.tensor([1.0, state_weight], device=self.device)
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for minibatch, batch in enumerate(generator):
            obs = batch.observations
            if self.debug_numerics_dir is not None:
                self._debug_phase = "ppo_update"
                self._debug_minibatch = minibatch
                self._debug_context = dict(obs.items()) | {
                    "actions": batch.actions,
                    "old_log_prob": batch.old_actions_log_prob,
                    "advantages": batch.advantages,
                    "returns": batch.returns,
                }
                self._debug_context.update(
                    {f"old_distribution.{i}": value for i, value in enumerate(batch.old_distribution_params)}
                )
                self._check_finite("minibatch_inputs", self._debug_context)
            branch = obs[POLICY_BRANCH]
            advantages = batch.advantages
            if self.normalize_advantage_per_mini_batch:
                advantages = self._normalize_advantages(advantages, branch)
            self.actor(obs, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(obs)
            entropy = self.actor.output_entropy
            if self.debug_numerics_dir is not None:
                self._check_finite(
                    "policy_distribution",
                    {
                        "mean": self.actor.output_mean,
                        "std": self.actor.output_std,
                        "log_prob": log_prob,
                        "entropy": entropy,
                        "values": values,
                    },
                )
            with torch.no_grad():
                kl = self.actor.get_kl_divergence(batch.old_distribution_params, self.actor.output_distribution_params)
                kl_stats = self._branch_statistics(kl, branch)
                kl_means = kl_stats[:, 0] / kl_stats[:, 2].clamp_min(1)
                self._adapt_learning_rate(kl_means.max())
                if self.debug_numerics_dir is not None:
                    self._check_finite("kl", {"kl": kl, "branch_means": kl_means})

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
            if self.debug_numerics_dir is not None:
                self._check_finite(
                    "ppo_loss",
                    {
                        "ratio": ratio,
                        "surrogate": surrogate,
                        "value_errors": value_errors,
                        "alignment": alignment,
                        "loss": loss,
                    },
                )

            self.optimizer.zero_grad()
            loss.backward()
            if self.debug_numerics_dir is not None:
                gradients = {
                    f"{owner}.{name}": parameter.grad
                    for owner, model in (("actor", self.actor), ("critic", self.critic))
                    for name, parameter in model.named_parameters()
                    if parameter.grad is not None
                }
                self._check_finite("gradients_before_reduce", gradients)
            if self.is_multi_gpu:
                self.reduce_parameters()
            if self.debug_numerics_dir is not None:
                self._check_finite("gradients_after_reduce", gradients)
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            if self.debug_numerics_dir is not None:
                self._check_finite("gradient_norm", {"actor": actor_grad_norm, "critic": critic_grad_norm})
            self.optimizer.step()
            if self.debug_numerics_dir is not None:
                self._check_finite(
                    "parameters_after_step",
                    {
                        f"{owner}.{name}": value
                        for owner, model in (("actor", self.actor), ("critic", self.critic))
                        for name, value in model.named_parameters()
                    },
                )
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
