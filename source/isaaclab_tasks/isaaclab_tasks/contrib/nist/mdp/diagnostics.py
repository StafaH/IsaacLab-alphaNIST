# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional joint diagnostics that leave control and simulation state untouched."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def log_joint_control_stats(env: ManagerBasedRLEnv, env_ids: Sequence[int] | None, asset_cfg: SceneEntityCfg) -> None:
    """Log velocity-limit utilization and actuator torque statistics for selected joints.

    Values are instantaneous population reductions over ``env_ids``, not averages over the
    interval between events. RMS velocity and applied torque retain each joint's units
    (rad/s and N*m for arm revolute joints). Utilization is the RMS of velocity normalized
    by each environment's soft limit; exceedance and saturation are fractions.
    Under implicit actuation, computed/applied torque are actuator estimates, not measured
    joint torques. Saturation indicates a difference between those estimates.

    Reductions remain device tensors in ``extras["log"]`` until consumed by the logger.
    No explicit device-to-host synchronization is performed by this term.

    Args:
        env: Environment owning the articulation and logging dictionary.
        env_ids: Population to summarize, or all environments when None.
        asset_cfg: Articulation and resolved joint selection.
    """
    robot = env.scene[asset_cfg.name]
    rows = slice(None) if env_ids is None else env_ids
    joint_ids = asset_cfg.joint_ids
    names = (
        robot.joint_names[joint_ids]
        if isinstance(joint_ids, slice)
        else [robot.joint_names[index] for index in joint_ids]
    )
    velocity = robot.data.joint_vel.torch[rows][:, joint_ids]
    limits = robot.data.soft_joint_vel_limits.torch[rows][:, joint_ids]
    applied = robot.data.applied_torque.torch[rows][:, joint_ids]
    computed = robot.data.computed_torque.torch[rows][:, joint_ids]
    utilization = velocity.abs() / limits.clamp_min(1e-9)
    statistics = {
        "JointVel/rms": velocity.square().mean(dim=0).sqrt(),
        "JointVel/util": utilization.square().mean(dim=0).sqrt(),
        "JointVel/frac_over_limit": (velocity.abs() > limits).float().mean(dim=0),
        "JointVel/max_util": utilization.amax(dim=0),
        "Torque/rms": applied.square().mean(dim=0).sqrt(),
        "Torque/rms_computed": computed.square().mean(dim=0).sqrt(),
        "Torque/sat_frac": ((computed - applied).abs() > 1e-6).float().mean(dim=0),
    }
    log = env.extras.setdefault("log", {})
    for prefix, values in statistics.items():
        log.update({f"{prefix}_{name}": values[index] for index, name in enumerate(names)})
