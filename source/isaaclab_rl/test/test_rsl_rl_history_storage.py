# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lossless history reconstruction, reset isolation and standard PPO batch parity."""

import pytest
import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from isaaclab.utils.buffers import CircularBuffer

from isaaclab_rl.rsl_rl.history_storage import HistoryRolloutStorage


def _observation(buffers: dict[str, CircularBuffer], step: int, num_envs: int) -> TensorDict:
    for camera, buffer in enumerate(buffers.values()):
        frame = torch.arange(num_envs * 6, dtype=torch.float32).reshape(num_envs, 2, 3, 1)
        buffer.append(frame + 1000 * step + 100 * camera)
    return TensorDict(
        {**{key: buffer.buffer.clone() for key, buffer in buffers.items()}, "policy": torch.full((num_envs, 2), step)},
        batch_size=[num_envs],
    )


def _transition(obs: TensorDict, dones: torch.Tensor) -> RolloutStorage.Transition:
    transition = RolloutStorage.Transition()
    transition.observations = obs
    n = obs.batch_size[0]
    transition.actions = torch.arange(n, dtype=torch.float32).reshape(n, 1)
    transition.rewards = torch.ones(n)
    transition.dones = dones
    transition.values = torch.zeros(n, 1)
    transition.actions_log_prob = torch.zeros(n, 1)
    transition.distribution_params = (torch.ones(n, 1), torch.full((n, 1), 2.0))
    return transition


@pytest.mark.parametrize("history", [1, 4])
@pytest.mark.parametrize("reset_mode", ["none", "asynchronous", "every_step"])
def test_history_matches_circular_buffer_across_resets_and_rollouts(history: int, reset_mode: str):
    """Reconstruction must match actual sensor histories, including rollout prefixes."""
    n, horizon = 4, 6
    buffers = {key: CircularBuffer(history, n, "cpu") for key in ("wrist_depth_1", "wrist_depth_2")}
    for step in range(history + 2):
        obs = _observation(buffers, step, n)
    storage = HistoryRolloutStorage("rl", n, horizon, obs, [1], history_keys=tuple(buffers))
    for rollout in range(3):
        expected = []
        reference = RolloutStorage("rl", n, horizon, obs, [1])
        for step in range(horizon):
            expected.append(obs.clone())
            dones = torch.zeros(n)
            if reset_mode == "every_step":
                dones[:] = 1
            elif reset_mode == "asynchronous":
                dones[(step + rollout) % n] = 1
                if step == horizon - 1:
                    dones[-1] = 1
            transition = _transition(obs, dones)
            with torch.inference_mode():
                storage.add_transition(transition)
            assert transition.observations is obs
            reference.add_transition(transition)
            for buffer in buffers.values():
                buffer.reset(dones.nonzero().flatten())
            obs = _observation(buffers, (rollout + 1) * horizon + step + history + 3, n)
        full = torch.stack(expected).flatten(0, 1)
        indices = torch.randperm(n * horizon)
        actual = storage.gather_observations(indices)
        assert set(actual.keys()) == set(full.keys())
        for key in full.keys():
            torch.testing.assert_close(actual[key], full[key][indices], rtol=0, atol=0)
        for tensor in (reference.advantages, reference.returns):
            tensor.copy_(torch.randn_like(tensor))
        storage.advantages.copy_(reference.advantages)
        storage.returns.copy_(reference.returns)
        rng = torch.get_rng_state()
        old_batches = list(reference.mini_batch_generator(3, 2))
        torch.set_rng_state(rng)
        new_batches = list(storage.mini_batch_generator(3, 2))
        for old, new in zip(old_batches, new_batches, strict=True):
            for key in old.observations.keys():
                torch.testing.assert_close(new.observations[key], old.observations[key], rtol=0, atol=0)
            for key in ("actions", "values", "advantages", "returns", "old_actions_log_prob"):
                torch.testing.assert_close(getattr(new, key), getattr(old, key), rtol=0, atol=0)
            for a, b in zip(old.old_distribution_params, new.old_distribution_params, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        if history > 1:
            dense_bytes = sum(reference.observations[key].numel() * obs[key].element_size() for key in buffers)
            assert storage.history_storage_bytes < dense_bytes
        storage.clear()


def test_history_stays_uncompressed_and_requires_complete_rollout():
    """Storage preserves precision and refuses to expose uninitialized frames."""
    obs = TensorDict({"depth": torch.rand(2, 4, 3, 3, 1), "policy": torch.zeros(2, 1)}, batch_size=[2])
    storage = HistoryRolloutStorage("rl", 2, 8, obs, [1], history_keys=("depth",))
    assert storage.history_frames["depth"].dtype == torch.float32
    assert storage.history_storage_bytes == (8 + 3) * 2 * 3 * 3 * 4
    with pytest.raises(RuntimeError, match="Fill the rollout"):
        storage.gather_observations(torch.tensor([0]))
    with pytest.raises(ValueError, match="feed-forward"):
        storage.recurrent_mini_batch_generator(1)
