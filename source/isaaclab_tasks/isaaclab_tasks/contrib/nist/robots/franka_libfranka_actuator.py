# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Explicit 1 kHz libfranka torque law used to identify and replay the SRL Franka.

Inputs include the commanded position, Desk-model gravity and bias forces, identified
passive losses, PD gains, and persistent filtered/sent torque state. Call once per 1 ms
physics step. This kernel is used by the sysid replay driver.
"""

import warp as wp

from isaaclab.actuators import ActuatorBaseCfg
from isaaclab.utils import configclass


@wp.kernel
def franka_libfranka_torque(
    joint_pos: wp.array(dtype=float),
    joint_vel: wp.array(dtype=float),
    signals: wp.array2d(dtype=float),
    gravity_forces: wp.array2d(dtype=float),
    bias_forces: wp.array2d(dtype=float),
    parameters: wp.array2d(dtype=float),
    joint_forces: wp.array(dtype=float),
    torque_state: wp.array2d(dtype=float),
    stiffness: wp.array(dtype=float),
    damping: wp.array(dtype=float),
    block_start: wp.array(dtype=int),
    local_step: int,
):
    env_id, joint_id = wp.tid()
    index = env_id * 9 + joint_id
    if joint_id == 7:
        width = signals[block_start[0] + local_step, 35]
        next_width = signals[block_start[0] + local_step + 1, 35]
        target_velocity = (next_width - width) * 500.0
        joint_forces[index] = wp.clamp(
            350.0 * (0.5 * width - joint_pos[index]) + 175.0 * (target_velocity - joint_vel[index]), -70.0, 70.0
        )
    elif joint_id == 8:
        joint_forces[index] = 0.0
    else:
        gravity = gravity_forces[env_id, joint_id]
        old = torque_state[env_id, joint_id]
        raw = (
            stiffness[joint_id] * (signals[block_start[0] + local_step, joint_id] - joint_pos[index])
            - damping[joint_id] * joint_vel[index]
            + bias_forces[env_id, joint_id]
            - gravity
        )
        limited = old + wp.clamp(raw - old, -0.999999, 0.999999)
        bound = 87.0
        if joint_id >= 4:
            bound = 12.0
        sent = wp.clamp(limited, -bound, bound)
        previous = torque_state[env_id, joint_id + 7]
        sent = previous + wp.clamp(sent - previous, -0.999999, 0.999999)
        filtered = old + wp.clamp(0.3858695 * (sent - old), -0.999999, 0.999999)
        torque_state[env_id, joint_id] = filtered
        torque_state[env_id, joint_id + 7] = sent
        loss = (
            parameters[joint_id, 0]
            + parameters[joint_id, 1] * joint_vel[index]
            + parameters[joint_id, 2] * wp.tanh(joint_vel[index] / 0.015)
        )
        joint_forces[index] = filtered + gravity - loss


@configclass
class FrankaLibfrankaActuatorCfg(ActuatorBaseCfg):
    """Libfranka parameters in the standard articulation actuator schema.

    Replay consumes these values directly. ``class_type`` stays unset until the
    training actuator supports the Desk-model compensation and 1 kHz torque state;
    using an ordinary PD actuator here would silently change the control law.
    The replay applies viscous and smoothed Coulomb losses explicitly, once.
    """

    torque_bias: dict[str, float] | float = 0.0
    """Constant passive torque loss [N m], subtracted from the compensated effort."""

    coulomb_friction: dict[str, float] | float = 0.0
    """Smoothed Coulomb torque [N m], using tanh(joint velocity / 0.015)."""

    command_delay_s: float = 0.0
    """Delay before a gripper width ramp starts [s]."""

    command_speed_ratio: float = 1.0
    """Multiplier of the recorded gripper command speed."""
