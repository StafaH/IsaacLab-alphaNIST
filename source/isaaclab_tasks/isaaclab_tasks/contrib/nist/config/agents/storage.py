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
from tensordict import TensorDict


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
        dones = self.dones.squeeze(-1).bool()
        starts = torch.ones_like(dones)
        starts[1:] = dones[:-1]
        ends = dones.clone()
        ends[-1] = True
        time = torch.arange(self.num_transitions_per_env, device=self.device)[:, None]
        batches = []
        # Episode boundaries and initial recurrent states are fixed across PPO
        # epochs. Build their indices once, in environment-major trajectory order.
        for i in range(num_mini_batches):
            start, stop = i * mini_batch_size, (i + 1) * mini_batch_size
            first = starts[:, start:stop].T.nonzero()
            last = ends[:, start:stop].T.nonzero()
            masks = time < (last[:, 1] - first[:, 1] + 1)
            indices = (time + first[:, 1]).clamp_max(self.num_transitions_per_env - 1), first[:, 0] + start
            hidden_states = []
            for saved in (self.saved_hidden_state_a, self.saved_hidden_state_c):
                if saved is None:
                    hidden_states.append(None)
                else:
                    states = [
                        state[first[:, 1], :, first[:, 0] + start].transpose(0, 1).contiguous() for state in saved
                    ]
                    hidden_states.append(states[0] if len(states) == 1 else states)
            batches.append((indices, masks, tuple(hidden_states)))

        for _ in range(num_epochs):
            for i, (indices, masks, hidden_states) in enumerate(batches):
                start, stop = i * mini_batch_size, (i + 1) * mini_batch_size
                # Gather only the current minibatch. Keeping padded observations
                # for every batch would multiply the visual rollout's memory.
                observations = {}
                for key, value in self.observations.items():
                    padded = value[indices]
                    padded.masked_fill_(~masks.reshape(*masks.shape, *([1] * (value.ndim - 2))), 0)
                    observations[key] = padded
                yield RolloutStorage.Batch(
                    observations=TensorDict(observations, batch_size=masks.shape, device=self.observations.device),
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
                    hidden_states=hidden_states,
                    masks=masks,
                )
