# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for NIST gripper command timing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .actions import RateLimitedBinaryJointPositionAction


@configclass
class RateLimitedBinaryJointPositionActionCfg(BinaryJointPositionActionCfg):
    """Binary position commands accepted at a configurable rate."""

    class_type: type[RateLimitedBinaryJointPositionAction] | str = "{DIR}.actions:RateLimitedBinaryJointPositionAction"

    control_hz: float = float("inf")
    """Positive command acceptance rate [Hz]. Infinity accepts every policy step.

    Finite rates are quantized to policy steps. For a noninteger period, successive
    intervals alternate between neighboring step counts to retain the requested average rate.
    Rates above the policy frequency accept every step.
    """
