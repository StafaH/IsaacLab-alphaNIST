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
- :class:`HoldableRelativeJointPositionAction` -- wraps
  :class:`~isaaclab.envs.mdp.actions.joint_actions.RelativeJointPositionAction` so the absolute
  target can be resolved once per policy step and held, rather than re-derived from the current
  joint position on every physics sub-step.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg, RelativeJointPositionActionCfg
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
from isaaclab.envs.mdp.actions.joint_actions import RelativeJointPositionAction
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

    @property
    def controller_state(self) -> torch.Tensor:
        """Accepted open flag and normalized remaining cooldown, shape [N, 2].

        A zero cooldown means the next policy command can be accepted. This is controller state,
        independent of the measured finger position.
        """
        remaining = ((self._hold_steps - self._steps_since_update) / self._hold_steps).clamp(0.0, 1.0)
        return torch.cat(((self.raw_actions >= 0.0).float(), remaining[:, None]), dim=-1)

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


class HoldableRelativeJointPositionAction(RelativeJointPositionAction):
    """Relative joint position action that can hold one absolute target per policy step.

    :class:`~isaaclab.envs.mdp.actions.joint_actions.RelativeJointPositionAction` adds the
    processed action to the *current* joint position inside :meth:`apply_actions`, which the
    environment calls once per physics sub-step whenever the backend does not fold the
    decimation loop. The target is therefore re-based ``decimation`` times per policy step and
    stays a fixed delta ahead of the joint, so the position error never decays.

    With ``cfg.hold_target`` the absolute target is resolved once, when the action arrives, and
    the same value is written on every sub-step. That matches a controller commanded at the
    policy rate and holding its setpoint in between, and lets the position error decay as the
    joint converges. Defaults to the re-basing behaviour.
    """

    cfg: HoldableRelativeJointPositionActionCfg

    def __init__(self, cfg: HoldableRelativeJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._held_target = torch.zeros(self.num_envs, len(self._joint_ids), device=self.device)

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        if self.cfg.hold_target:
            # resolve against the joint position at command time, then keep it fixed
            self._held_target[:] = self.processed_actions + self._asset.data.joint_pos.torch[:, self._joint_ids]

    def apply_actions(self) -> None:
        if not self.cfg.hold_target:
            super().apply_actions()
            return
        self._asset.set_joint_position_target_index(target=self._held_target, joint_ids=self._joint_ids)


@configclass
class HoldableRelativeJointPositionActionCfg(RelativeJointPositionActionCfg):
    """Configuration for :class:`HoldableRelativeJointPositionAction`."""

    class_type: type[HoldableRelativeJointPositionAction] = HoldableRelativeJointPositionAction

    hold_target: bool = False
    """Whether to resolve the absolute target once per policy step and hold it.

    Defaults to False, i.e. the target is re-based on the current joint position on every
    physics sub-step, preserving :class:`RelativeJointPositionAction` behaviour.
    """
