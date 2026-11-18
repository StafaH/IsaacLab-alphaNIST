# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deployment observations, held actions, and physical metrics for NIST reaching."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_mul

from isaaclab_tasks.core.reach.precise_mdp import PrecisePoseCommand, PrecisePoseCommandCfg

from .assembly_keypoints import PANDA_HAND
from .mdp.actions import HoldableRelativeJointPositionAction, HoldableRelativeJointPositionActionCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg


class ReachRelativeJointPositionAction(HoldableRelativeJointPositionAction):
    """Hold one measured-position-relative target, bounded by joint limits."""

    cfg: ReachRelativeJointPositionActionCfg

    def __init__(self, cfg: ReachRelativeJointPositionActionCfg, env: ManagerBasedRLEnv):
        """Initialize a held command with a positive normalized action bound."""
        if cfg.normalized_action_limit <= 0.0:
            raise ValueError("normalized_action_limit must be positive.")
        super().__init__(cfg, env)

    def process_actions(self, actions: torch.Tensor) -> None:
        """Resolve normalized commands into bounded, held joint targets [rad]."""
        limit = self.cfg.normalized_action_limit
        super().process_actions(actions.clamp(-limit, limit))
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        outside = (self._held_target < limits[..., 0]) | (self._held_target > limits[..., 1])
        self.joint_limit_clip_fraction = outside.float().mean()
        self._held_target.clamp_(limits[..., 0], limits[..., 1])
        self.joint_increment = self._held_target - self._asset.data.joint_pos.torch[:, self._joint_ids]


@configclass
class ReachRelativeJointPositionActionCfg(HoldableRelativeJointPositionActionCfg):
    """Deployment arm commands with a target held through all physics substeps."""

    class_type: type = ReachRelativeJointPositionAction
    hold_target: bool = True
    normalized_action_limit: float = 1.0
    """Symmetric bound on normalized commands, applied before joint scaling."""


class ReachJointHistory(ManagerTermBase):
    """Pack newest-first arm position [rad] and previous raw-action histories."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        """Initialize histories from the current arm state and zero actions.

        Args:
            cfg: Observation configuration, including the number of history samples.
            env: Environment owning the arm and action manager.
        """
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.joint_ids, _ = self.robot.find_joints([f"panda_joint{i}" for i in range(1, 8)], preserve_order=True)
        self.length = cfg.params.get("history_length", 5)
        if self.length < 1:
            raise ValueError("history_length must be positive.")
        self.q = self.robot.data.joint_pos.torch[:, self.joint_ids, None].transpose(1, 2).repeat(1, self.length, 1)
        self.actions = torch.zeros_like(self.q)
        self.last_step = env.common_step_counter

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Repeat initial joint samples and clear actions for the selected environments."""
        ids = slice(None) if env_ids is None else env_ids
        self.q[ids] = self.robot.data.joint_pos.torch[ids][:, self.joint_ids, None].transpose(1, 2)
        self.actions[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, history_length: int = 5, include_actions: bool = True) -> torch.Tensor:
        """Return joint samples [rad] and raw actions, shape [N, H * (7 or 14)]."""
        if self.last_step != env.common_step_counter:
            self.q[:, 1:] = self.q[:, :-1].clone()
            self.actions[:, 1:] = self.actions[:, :-1].clone()
            self.q[:, 0] = self.robot.data.joint_pos.torch[:, self.joint_ids]
            self.actions[:, 0] = env.action_manager.get_term("arm_action").raw_actions
            self.last_step = env.common_step_counter
        q = self.q.flatten(1)
        return torch.cat((q, self.actions.flatten(1)), dim=-1) if include_actions else q


class NistReachPoseCommand(PrecisePoseCommand):
    """Track the NIST grasp TCP and capture terminal errors before auto-reset."""

    def __init__(self, cfg: NistReachPoseCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the calibrated TCP and episode error buffers.

        Args:
            cfg: Goal sampling, TCP transform, and strict success configuration.
            env: Environment owning the command.
        """
        super().__init__(cfg, env)
        self.tcp_rotation = torch.tensor(cfg.tcp_rotation, device=self.device).expand(self.num_envs, -1)
        self.last_errors = torch.zeros(self.num_envs, 4, device=self.device)
        self.error_sum = torch.zeros(self.num_envs, 2, device=self.device)
        self.error_steps = torch.zeros(self.num_envs, device=self.device)
        self.previous_keypoint_error = torch.zeros(self.num_envs, device=self.device)
        self.keypoint_progress = torch.zeros(self.num_envs, device=self.device)
        self._keypoint_step = -1

    def tcp_state_w(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        position, rotation, linear, angular = super().tcp_state_w()
        return position, quat_mul(rotation, self.tcp_rotation), linear, angular

    def compute_success(self) -> torch.Tensor:
        """Track strict success and capture physical errors before any auto-reset."""
        new_step = self._last_success_step != self._env.common_step_counter
        success = super().compute_success()
        if new_step:
            self._env.extras.pop("reach_terminal", None)
            p, r = self._compute_error()
            _, _, v, w = self.tcp_state_w()
            self.last_errors = torch.stack((p, r, v.norm(dim=-1), w.norm(dim=-1)), dim=-1)
            self.error_sum += self.last_errors[:, :2]
            self.error_steps += 1
            self._env.extras["log"] = {
                "pose/pos_dist_m": p.mean(),
                "pose/rot_dist_rad": r.mean(),
                "pose/rot_dist_deg": torch.rad2deg(r).mean(),
                "control/action_clip_fraction": (self._env.action_manager.action.abs() >= 1.0).float().mean(),
            }
            action = self._env.action_manager.get_term("arm_action")
            self._env.extras["log"]["control/joint_limit_clip_fraction"] = action.joint_limit_clip_fraction
            for joint, increment in enumerate(action.joint_increment.abs().mean(dim=0), start=1):
                self._env.extras["log"][f"control/joint{joint}_increment_rad"] = increment
        return success

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float | torch.Tensor]:
        """Return errors from newly completed episodes and resample their goals."""
        ids = slice(None) if env_ids is None else env_ids
        valid = self.error_steps[ids] > 0
        values = self.last_errors[ids][valid].clone()
        succeeded = self._succeeded[ids][valid].clone()
        timeouts = self._env.termination_manager.time_outs[ids][valid].clone()
        episode_means = self.error_sum[ids][valid] / self.error_steps[ids][valid, None].clamp_min(1)
        extras = super().reset(env_ids)
        if values.numel():
            for column, name in enumerate(("pos_dist_m", "rot_dist_rad")):
                extras[f"episode_mean/{name}"] = episode_means[:, column]
                extras[f"terminal/{name}"] = values[:, column]
                extras[f"terminal/{name}_p50"] = values[:, column].median()
                extras[f"terminal/{name}_p95"] = values[:, column].quantile(0.95)
                for label, mask in (
                    ("success", succeeded),
                    ("timeout", timeouts & ~succeeded),
                    ("other", ~timeouts & ~succeeded),
                ):
                    if mask.any():
                        extras[f"terminal/{label}/{name}"] = values[mask, column]
            extras["terminal/count"] = len(values)
            extras["pose/pos_dist_m"] = self.last_errors[:, 0].mean()
            extras["pose/rot_dist_rad"] = self.last_errors[:, 1].mean()
            self._env.extras["reach_terminal"] = values
        self.error_sum[ids] = 0.0
        self.error_steps[ids] = 0.0
        self.previous_keypoint_error[ids] = 0.0
        return extras


@configclass
class NistReachPoseCommandCfg(PrecisePoseCommandCfg):
    """NIST grasp frame: hand offset [m] and quaternion in xyzw order."""

    class_type: type = NistReachPoseCommand
    position_success_threshold: float = 0.0025
    """TCP position tolerance [m]."""
    orientation_success_threshold: float = math.radians(1.0)
    """TCP orientation tolerance [rad]."""
    tcp_offset: tuple[float, float, float] = PANDA_HAND.gripper_center_grasp_point.pos
    tcp_rotation: tuple[float, float, float, float] = PANDA_HAND.gripper_center_grasp_point.quat


def reach_goal_rot_6d(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    """Return base-frame TCP goal position [m] and the first two rotation rows, shape [N, 9]."""
    goal = env.command_manager.get_term(command_name).command
    return torch.cat((goal[:, :3], matrix_from_quat(goal[:, 3:])[:, :2].flatten(1)), dim=-1)


def reach_keypoint_error(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    """Return mean six-axis TCP keypoint distance [m], shape [N]."""
    command = env.command_manager.get_term(command_name)
    command.pose_error_b()
    p, q, _, _ = command.tcp_state_w()
    points = torch.cat((torch.eye(3, device=env.device), -torch.eye(3, device=env.device))) * 0.1
    points = points.expand(env.num_envs, -1, -1)
    current = p[:, None] + quat_apply(q[:, None].expand(-1, 6, -1), points)
    goal = command.pose_command_w
    target = goal[:, None, :3] + quat_apply(goal[:, None, 3:].expand(-1, 6, -1), points)
    return (current - target).norm(dim=-1).mean(dim=-1)


def reach_keypoint_tracking(env: ManagerBasedRLEnv, scale: float, command_name: str = "ee_pose") -> torch.Tensor:
    """Return exponential pose tracking with distance coefficient [1/m], shape [N]."""
    return torch.exp(-scale * reach_keypoint_error(env, command_name))


def reach_keypoint_progress(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    """Return keypoint improvement [m] since the preceding control step, shape [N]."""
    command = env.command_manager.get_term(command_name)
    if command._keypoint_step != env.common_step_counter:
        error = reach_keypoint_error(env, command_name)
        command.keypoint_progress = torch.where(
            env.episode_length_buf > 1, command.previous_keypoint_error - error, 0.0
        )
        command.previous_keypoint_error = error
        command._keypoint_step = env.common_step_counter
    return command.keypoint_progress
