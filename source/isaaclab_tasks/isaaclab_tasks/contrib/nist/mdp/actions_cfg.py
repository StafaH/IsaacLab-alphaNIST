# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for NIST gripper timing and camera gaze actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
from isaaclab.managers import ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .actions import RateLimitedBinaryJointPositionAction
    from .gaze import NistGazeAction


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


@configclass
class NistGazeActionCfg(ActionTermCfg):
    """Incremental camera tilt/pan with a deferred visual action implementation."""

    class_type: type[NistGazeAction] | str = "{DIR}.gaze:NistGazeAction"
    asset_name: str = "robot"
    max_delta: float = 0.12  # Maximum tilt/pan increment per control step [rad].
    angle_limit: float = 1.2  # Absolute tilt/pan bound [rad].
