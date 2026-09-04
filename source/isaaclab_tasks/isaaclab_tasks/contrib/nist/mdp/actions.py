# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action terms shared across NIST tasks.

- :class:`RateLimitedBinaryJointPositionAction` -- wraps
  :class:`~isaaclab.envs.mdp.actions.binary_joint_actions.BinaryJointPositionAction` so it
  only accepts a new target at a configured rate, holding the previous command in between.
  Useful for matching real hardware (e.g. grippers) whose controller accepts target updates
  slower than the policy control rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class RateLimitedBinaryJointPositionAction(BinaryJointPositionAction):
    """Binary joint position action that only accepts a new target at ``cfg.control_hz``.

    Between updates, the last accepted command is re-applied every environment step, matching
    hardware whose gripper controller accepts target updates slower than the arm/policy rate.
    """

    cfg: RateLimitedBinaryJointPositionActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: RateLimitedBinaryJointPositionActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        if cfg.control_hz <= 0.0:
            raise ValueError(f"'control_hz' must be positive, got {cfg.control_hz}.")
        # control_hz >= the policy rate collapses to accepting a target every step (no limiting)
        self._hold_steps = max(1.0, (1.0 / cfg.control_hz) / env.step_dt)
        self._held_raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
        # start at the hold period so the first call accepts a target immediately
        self._steps_since_update = torch.full((self.num_envs,), self._hold_steps, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        update_mask = self._steps_since_update >= self._hold_steps
        self._held_raw_actions[update_mask] = actions[update_mask]
        self._steps_since_update[update_mask] -= self._hold_steps
        self._steps_since_update += 1.0
        super().process_actions(self._held_raw_actions)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._held_raw_actions[env_ids] = 0.0
        # force a fresh target on the first step of the new episode
        self._steps_since_update[env_ids] = self._hold_steps


@configclass
class RateLimitedBinaryJointPositionActionCfg(BinaryJointPositionActionCfg):
    """Configuration for :class:`RateLimitedBinaryJointPositionAction`."""

    class_type: type[RateLimitedBinaryJointPositionAction] = RateLimitedBinaryJointPositionAction

    control_hz: float = float("inf")
    """Rate [Hz] at which the term accepts a new target from the policy.

    Defaults to ``inf``, i.e. a new target is accepted every environment step (equivalent to
    plain :class:`~isaaclab.envs.mdp.actions.binary_joint_actions.BinaryJointPositionAction`).
    """
