# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observations and rewards for decision-aware Factory control."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def factory_gripper_controller_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the accepted open flag and normalized cooldown, shape [N, 2]."""
    return env.action_manager.get_term("gripper_action").controller_state


def factory_normalized_joint_velocity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return arm velocities divided by soft velocity limits, shape [N, J]."""
    robot = env.scene[asset_cfg.name]
    return (
        robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
        / robot.data.soft_joint_vel_limits.torch[:, asset_cfg.joint_ids]
    )


def factory_arm_action_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return squared arm commands in policy units, capped at 5000, shape [N]."""
    return env.action_manager.action[:, :7].square().sum(-1).clamp(max=5000.0)


def factory_arm_action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return squared changes in arm commands in policy units, capped at 5000, shape [N]."""
    return (env.action_manager.action[:, :7] - env.action_manager.prev_action[:, :7]).square().sum(-1).clamp(max=5000.0)


class FactoryAcceptedGripperSwitch(ManagerTermBase):
    """Penalize accepted open/close transitions, excluding each episode's first command."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        """Initialize per-environment accepted-command tracking.

        Args:
            cfg: Reward-term configuration.
            env: Environment owning the rate-limited gripper action.
        """
        super().__init__(cfg, env)
        self._gripper = env.action_manager.get_term("gripper_action")
        self._previous = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._initialized = torch.zeros_like(self._previous)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        """Return one for an accepted command switch and zero otherwise, shape [N]."""
        opened = self._gripper.raw_actions[:, 0] >= 0.0
        switched = (opened != self._previous) & self._initialized
        self._previous.copy_(opened)
        self._initialized.fill_(True)
        return switched.float()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Make the first command free for the selected episodes."""
        self._initialized[slice(None) if env_ids is None else env_ids] = False
