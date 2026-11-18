# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST actions with explicit gripper command timing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .actions_cfg import RateLimitedBinaryJointPositionActionCfg


class RateLimitedBinaryJointPositionAction(BinaryJointPositionAction):
    """Hold the accepted gripper command until its next decision opportunity.

    The first command after reset is accepted immediately. Later commands are accepted at
    ``control_hz`` and otherwise ignored. Only :meth:`process_actions` advances the cooldown;
    physics substeps reapply the same position targets. Boolean commands are converted to
    signed values so that ``False`` remains a close command when held in a float buffer.
    """

    is_graphable = True
    cfg: RateLimitedBinaryJointPositionActionCfg

    def __init__(self, cfg: RateLimitedBinaryJointPositionActionCfg, env: ManagerBasedEnv) -> None:
        """Initialize the controller with every environment ready for its first command."""
        if not cfg.control_hz > 0.0:
            raise ValueError("'control_hz' must be positive.")
        super().__init__(cfg, env)
        self._hold_steps = max(1.0, 1.0 / cfg.control_hz / env.step_dt)
        self._steps_since_update = torch.full((self.num_envs,), self._hold_steps, device=self.device)

    @property
    def controller_state(self) -> torch.Tensor:
        """Accepted open flag and normalized cooldown, shape (N, 2).

        The cooldown is zero when the next policy step can accept a command. Before the
        first command, the open flag follows the parent action's zero-valued reset buffer;
        it describes controller state, not measured finger position.
        """
        remaining = ((self._hold_steps - self._steps_since_update) / self._hold_steps).clamp(0.0, 1.0)
        return torch.stack(((self.raw_actions[:, 0] >= 0.0).float(), remaining), dim=-1)

    def process_actions(self, actions: torch.Tensor) -> None:
        """Accept ready commands and retain previous commands during cooldown."""
        if actions.dtype == torch.bool:
            actions = torch.where(actions, 1.0, -1.0)
        ready = self._steps_since_update >= self._hold_steps
        super().process_actions(torch.where(ready[:, None], actions, self.raw_actions))
        self._steps_since_update[:] = (
            torch.where(ready, self._steps_since_update - self._hold_steps, self._steps_since_update) + 1.0
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Make only the reset environments ready to accept their next command."""
        super().reset(env_ids)
        self._steps_since_update[slice(None) if env_ids is None else env_ids] = self._hold_steps
