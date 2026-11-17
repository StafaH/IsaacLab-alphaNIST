# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Memory-bounded recurrent storage for the pinned RSL-RL normalization branch."""

from collections.abc import Generator

import torch
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import split_and_pad_trajectories


class RecurrentRolloutStorage(RolloutStorage):
    """Pad only the current environment minibatch, for PPO and distillation."""

    def recurrent_mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[RolloutStorage.Batch, None, None]:
        """Yield trajectory mini-batches with masks and recurrent hidden states."""
        if self.training_type not in ("rl", "distillation"):
            raise ValueError("Recurrent batches require reinforcement learning or distillation storage.")
        if num_mini_batches < 1 or self.num_envs % num_mini_batches:
            raise ValueError("Environment count must be divisible by num_mini_batches.")
        is_rl = self.training_type == "rl"
        mini_batch_size = self.num_envs // num_mini_batches

        for ep in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                # Select the indices for the mini-batch
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size

                # Pad only this mini-batch: visual observations can make padding
                # the full rollout prohibitively large as episodes get shorter.
                padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(
                    self.observations[:, start:stop], self.dones[:, start:stop]
                )

                dones = self.dones.squeeze(-1)
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                last_was_done[0] = True
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size

                # Handle the hidden states
                # Reshape to [num_envs, time, num layers, hidden dim]
                # Original shape: [time, num_layers, num_envs, hidden_dim])
                last_was_done = last_was_done.permute(1, 0)
                # Take only time steps after dones (flattens num envs and time dimensions),
                # take a batch of trajectories and finally reshape back to [num_layers, batch, hidden_dim]
                if self.saved_hidden_state_a is not None:
                    hidden_state_a_batch = [
                        saved_hidden_state.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                        .transpose(1, 0)
                        .contiguous()
                        for saved_hidden_state in self.saved_hidden_state_a
                    ]
                    # Remove the tuple for GRU
                    hidden_state_a_batch = (
                        hidden_state_a_batch[0] if len(hidden_state_a_batch) == 1 else hidden_state_a_batch
                    )
                else:
                    hidden_state_a_batch = None
                if self.saved_hidden_state_c is not None:
                    hidden_state_c_batch = [
                        saved_hidden_state.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                        .transpose(1, 0)
                        .contiguous()
                        for saved_hidden_state in self.saved_hidden_state_c
                    ]
                    hidden_state_c_batch = (
                        hidden_state_c_batch[0] if len(hidden_state_c_batch) == 1 else hidden_state_c_batch
                    )
                else:
                    hidden_state_c_batch = None

                # Yield the mini-batch
                yield RolloutStorage.Batch(
                    observations=padded_obs_trajectories,
                    actions=self.actions[:, start:stop],
                    values=self.values[:, start:stop] if is_rl else None,
                    advantages=self.advantages[:, start:stop] if is_rl else None,
                    returns=self.returns[:, start:stop] if is_rl else None,
                    old_actions_log_prob=self.actions_log_prob[:, start:stop] if is_rl else None,
                    old_distribution_params=tuple(p[:, start:stop] for p in self.distribution_params)
                    if is_rl
                    else None,
                    privileged_actions=self.privileged_actions[:, start:stop] if not is_rl else None,
                    dones=self.dones[:, start:stop],
                    hidden_states=(hidden_state_a_batch, hidden_state_c_batch),  # type: ignore
                    masks=trajectory_masks,
                )

                first_traj = last_traj
