# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flexiv SRL plant parameters and the residual torque law used by SysID replay."""

import warp as wp

from isaaclab.actuators import ActuatorBaseCfg
from isaaclab.utils import configclass


@wp.kernel
def flexiv_srl_residual_torque(
    position_indices: wp.array[int],
    velocity_indices: wp.array[int],
    bias: wp.array[float],
    coulomb: wp.array[float],
    stiffness: wp.array[float],
    reference: wp.array[float],
    smoothing: wp.array[float],
    position: wp.array[float],
    velocity: wp.array[float],
    command: wp.array[float],
    effort: wp.array[float],
):
    i = wp.tid()
    dof = velocity_indices[i]
    load = (
        bias[i]
        + coulomb[i] * wp.tanh(velocity[dof] / smoothing[i])
        + stiffness[i] * (position[position_indices[i]] - reference[i])
    )
    effort[dof] = command[dof] - load


@configclass
class FlexivSrlActuatorCfg(ActuatorBaseCfg):
    """Effective plant downstream of the firmware-compensated SRL controller.

    Replay applies bias, spring load and smooth Coulomb friction once per physics
    step. Native Newton damping and armature supply viscous losses and reflected
    inertia. These are plant parameters, not replacement SRL controller gains.
    Like Franka's explicit replay config, ``class_type`` remains unset until the
    controller is integrated into the training actuator lifecycle.
    """

    torque_bias: dict[str, float] | float = 0.0
    """Constant passive torque loss [N m], subtracted from commanded effort."""

    coulomb_friction: dict[str, float] | float = 0.0
    """Smooth Coulomb torque [N m], separate from solver dry friction."""

    load_stiffness: dict[str, float] | float = 0.0
    """Posture-dependent passive load stiffness [N m/rad]."""

    load_reference: dict[str, float] | float = 0.0
    """Joint position at which the passive spring load is zero [rad]."""

    coulomb_smoothing: dict[str, float] | float = 0.02
    """Positive velocity scale in ``tanh(qdot / smoothing)`` [rad/s]."""
