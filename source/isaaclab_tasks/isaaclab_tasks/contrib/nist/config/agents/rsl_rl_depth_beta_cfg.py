# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in shared-decoder depth PPO with bounded arms and a decision-aware gripper."""

from isaaclab.utils import configclass

from ..franka_factory_cfg import FRANKA_ARM_LIMITS, FRANKA_ARM_SCALES
from .rsl_rl_visual_cfg import FactorySharedDecoderPPORunnerCfg


@configclass
class FactoryDecisionBetaDistributionCfg:
    """Beta concentrations control arm variance; std bounds apply only to the gripper."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.state_policy:FactoryDecisionBetaDistribution"
    arm_action_caps: tuple[float, ...] = tuple(
        FRANKA_ARM_LIMITS[joint][1] / scale for joint, scale in FRANKA_ARM_SCALES.items()
    )
    init_arm_std: float = 1.0
    init_gripper_std: float = 1.0
    gripper_std_range: tuple[float, float] = (0.05, 2.0)


@configclass
class FactoryDepthBetaPPORunnerCfg(FactorySharedDecoderPPORunnerCfg):
    """Keep shared-decoder PPO while selecting bounded, controller-aware actions."""

    experiment_name = "factory_depth_beta_ppo"
    actor = FactorySharedDecoderPPORunnerCfg().actor.replace(
        class_name="isaaclab_tasks.contrib.nist.config.agents.decision_visual_policy:SharedDecoderDecisionActor",
        distribution_cfg=FactoryDecisionBetaDistributionCfg(),
    )
