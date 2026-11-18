# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional joint diagnostics that leave control and simulation state untouched."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class log_joint_control_stats(ManagerTermBase):
    """Sample joint velocity utilization and actuator torque with reusable reduction workspace.

    Values are instantaneous population reductions over ``env_ids``, not interval averages.
    RMS velocity and applied torque retain each joint's units (rad/s and N*m for arm
    revolute joints). Utilization is RMS velocity normalized by each environment's soft
    limit; exceedance and saturation are fractions. Under implicit actuation, computed
    and applied torque are actuator estimates; saturation measures their difference.

    Joint selection, metric keys, and scratch buffers are initialized once. Each published
    sample owns a small result tensor because loggers can retain it across later calls.
    No explicit device-to-host synchronization is performed by this term.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg = cfg.params["asset_cfg"]
        self.robot = env.scene[asset_cfg.name]
        ids = asset_cfg.joint_ids
        ids = list(range(len(self.robot.joint_names)))[ids] if isinstance(ids, slice) else ids
        self.joint_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        prefixes = (
            "JointVel/rms",
            "JointVel/util",
            "JointVel/frac_over_limit",
            "JointVel/max_util",
            "Torque/rms",
            "Torque/rms_computed",
            "Torque/sat_frac",
        )
        self.keys = tuple(f"{prefix}_{self.robot.joint_names[index]}" for prefix in prefixes for index in ids)
        source = self.robot.data.joint_vel.torch
        self.work = source.new_empty((4, env.num_envs, len(ids))).unbind(0)
        self.rows = source.new_empty(source.shape)
        self.mask = torch.empty((env.num_envs, len(ids)), device=env.device, dtype=torch.bool)
        self.statistics = source.new_empty((len(prefixes), len(ids)))
        self.reductions = self.statistics.unbind(0)

    def __call__(self, env: ManagerBasedRLEnv, env_ids: Sequence[int] | None, asset_cfg: SceneEntityCfg) -> None:
        data = self.robot.data
        sources = (
            data.joint_vel.torch,
            data.soft_joint_vel_limits.torch,
            data.applied_torque.torch,
            data.computed_torque.torch,
        )
        work, mask = self.work, self.mask
        if env_ids is not None:
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
            count = len(env_ids)
            rows = self.rows[:count]
            work, mask = tuple(buffer[:count] for buffer in work), mask[:count]
        for source, target in zip(sources, work):
            if env_ids is not None:
                torch.index_select(source, 0, env_ids, out=rows)
                source = rows
            torch.index_select(source, 1, self.joint_ids, out=target)
        velocity, limits, applied, computed = work
        velocity_rms, utilization_rms, over_limit, max_util, applied_rms, computed_rms, saturation = self.reductions
        velocity.abs_()
        torch.gt(velocity, limits, out=mask)
        limits.clamp_min_(1e-9)
        torch.div(velocity, limits, out=limits)
        torch.amax(limits, dim=0, out=max_util)
        velocity.square_()
        torch.mean(velocity, dim=0, out=velocity_rms).sqrt_()
        # Reuse the reduced velocity buffer for mask conversion instead of allocating a float copy.
        velocity.copy_(mask)
        torch.mean(velocity, dim=0, out=over_limit)
        limits.square_()
        torch.mean(limits, dim=0, out=utilization_rms).sqrt_()
        torch.square(computed, out=velocity)
        torch.mean(velocity, dim=0, out=computed_rms).sqrt_()
        computed.sub_(applied).abs_()
        torch.gt(computed, 1e-6, out=mask)
        velocity.copy_(mask)
        torch.mean(velocity, dim=0, out=saturation)
        applied.square_()
        torch.mean(applied, dim=0, out=applied_rms).sqrt_()
        env.extras["log"].update(zip(self.keys, self.statistics.clone().flatten()))
