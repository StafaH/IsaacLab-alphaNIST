# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lossless frame-history storage for feed-forward RSL-RL policies."""

from collections.abc import Generator

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict


class HistoryRolloutStorage(RolloutStorage):
    """Store overlapping frame histories once and reconstruct shuffled minibatches.

    Selected observations have shape ``[env, history, ...]`` in oldest-to-newest
    order. The first transition retains its full prefix; subsequent transitions
    retain only the newest frame. After a done flag, reconstruction repeats the
    first frame of the new episode, matching Isaac Lab's ``CircularBuffer``.

    Image values retain their original dtype. Reset indices are storage-only
    metadata and are never included in observations returned to the policy.
    ``observations`` contains only non-history groups; use
    :meth:`gather_observations` to retrieve complete policy observations.

    Only feed-forward reinforcement learning is supported. The caller must
    append exactly one history observation per environment step and provide
    done flags for that step. Histories must use first-frame backfill on reset.
    """

    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        device: str = "cpu",
        *,
        history_keys: tuple[str, ...],
    ) -> None:
        """Allocate unique frames and the ordinary non-image rollout buffers.

        Args:
            training_type: Must be ``"rl"``.
            num_envs: Number of parallel environments.
            num_transitions_per_env: Number of steps per rollout.
            obs: Example observations with a leading environment dimension.
            actions_shape: Action dimensions following the environment dimension.
            device: Device holding both frames and ordinary rollout data.
            history_keys: Observation groups containing oldest-to-newest histories.

        Raises:
            ValueError: If training mode, history keys, or history shapes are invalid.
        """
        if training_type != "rl":
            raise ValueError("HistoryRolloutStorage supports reinforcement learning only.")
        if not history_keys or len(set(history_keys)) != len(history_keys):
            raise ValueError("history_keys must be non-empty and unique.")
        for key in history_keys:
            if key not in obs.keys() or obs[key].ndim < 3 or obs[key].shape[1] < 1:
                raise ValueError(f"History group {key!r} must have shape [env, history, ...].")
        self.history_keys = history_keys
        self.history_lengths = {key: obs[key].shape[1] for key in history_keys}
        self.history_frames = {
            key: torch.empty(
                num_transitions_per_env + self.history_lengths[key] - 1,
                num_envs,
                *obs[key].shape[2:],
                dtype=obs[key].dtype,
                device=device,
            )
            for key in history_keys
        }
        self._initial_episode_start = -max(self.history_lengths.values())
        self._last_episode_start = torch.full((num_envs,), self._initial_episode_start, dtype=torch.long, device=device)
        self._episode_starts = torch.empty(num_transitions_per_env, num_envs, dtype=torch.long, device=device)
        self._history_offsets = {
            key: torch.arange(length, device=device) for key, length in self.history_lengths.items()
        }
        super().__init__(
            training_type, num_envs, num_transitions_per_env, obs.exclude(*history_keys), actions_shape, device
        )

    @property
    def history_storage_bytes(self) -> int:
        """Number of bytes allocated for unique frames, excluding reset indices."""
        return sum(value.numel() * value.element_size() for value in self.history_frames.values())

    def add_transition(self, transition: RolloutStorage.Transition) -> None:
        """Store a transition without duplicating overlapping history frames."""
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! Call clear() before adding new transitions.")
        if any(state is not None for state in transition.hidden_states):
            raise ValueError("HistoryRolloutStorage requires a feed-forward policy and critic.")
        observations = transition.observations
        for key, frames in self.history_frames.items():
            history = observations[key]
            length = self.history_lengths[key]
            if history.shape != (self.num_envs, length, *frames.shape[2:]) or history.dtype != frames.dtype:
                raise ValueError(f"History group {key!r} changed shape or dtype during collection.")
            if self.step == 0:
                frames[: length - 1].copy_(history[:, :-1].movedim(1, 0))
            frames[self.step + length - 1].copy_(history[:, -1])
        if self.step > 0:
            self._last_episode_start.copy_(
                torch.where(self.dones[self.step - 1, :, 0].bool(), self.step, self._last_episode_start)
            )
        self._episode_starts[self.step].copy_(self._last_episode_start)
        transition.observations = observations.exclude(*self.history_keys)
        try:
            super().add_transition(transition)
        finally:
            transition.observations = observations

    def clear(self) -> None:
        """Begin a new rollout whose prefix will come from its first observation."""
        super().clear()
        self._last_episode_start.fill_(self._initial_episode_start)

    def gather_observations(self, indices: torch.Tensor) -> TensorDict:
        """Reconstruct complete observations in the requested flat index order.

        Args:
            indices: Flat ``step * num_envs + env`` indices into a complete rollout.

        Returns:
            Observations with batch size ``[len(indices)]`` and original history shapes.

        Raises:
            RuntimeError: If the rollout has not been filled.
            ValueError: If indices are not a one-dimensional integer tensor.
        """
        if self.step != self.num_transitions_per_env:
            raise RuntimeError("Fill the rollout before gathering history observations.")
        if indices.ndim != 1 or indices.dtype != torch.long:
            raise ValueError("indices must be a one-dimensional torch.long tensor.")
        observations = self.observations.flatten(0, 1)[indices]
        steps = torch.div(indices, self.num_envs, rounding_mode="floor")
        envs = indices % self.num_envs
        starts = self._episode_starts[steps, envs]
        for key, frames in self.history_frames.items():
            offsets = self._history_offsets[key]
            frame_indices = torch.maximum(steps[:, None] + offsets, starts[:, None] + len(offsets) - 1)
            observations[key] = frames[frame_indices, envs[:, None]]
        return observations

    def mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[RolloutStorage.Batch, None, None]:
        """Yield the standard PPO permutation with histories reconstructed on demand."""
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)
        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                batch_indices = indices[i * mini_batch_size : (i + 1) * mini_batch_size]
                yield RolloutStorage.Batch(
                    observations=self.gather_observations(batch_indices),
                    actions=self.actions.flatten(0, 1)[batch_indices],
                    values=self.values.flatten(0, 1)[batch_indices],
                    advantages=self.advantages.flatten(0, 1)[batch_indices],
                    returns=self.returns.flatten(0, 1)[batch_indices],
                    old_actions_log_prob=self.actions_log_prob.flatten(0, 1)[batch_indices],
                    old_distribution_params=tuple(p.flatten(0, 1)[batch_indices] for p in self.distribution_params),
                )

    def recurrent_mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[RolloutStorage.Batch, None, None]:
        """Reject recurrent consumers that require a different trajectory layout."""
        raise ValueError("HistoryRolloutStorage supports feed-forward minibatches only.")
