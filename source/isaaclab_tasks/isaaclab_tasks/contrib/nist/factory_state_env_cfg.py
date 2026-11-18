# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Camera-free Factory state policy with controller-aware observations and rewards."""

from isaaclab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from .config.franka_factory_cfg import RobotActionsCfg
from .factory_variant_env_cfg import FactoryVariantEnvCfg, FactoryVariantObservationsCfg, FactoryVariantRewardsCfg


@configclass
class FactoryStateObservationsCfg(FactoryVariantObservationsCfg):
    """Five-frame privileged state history plus current arm velocity and controller state."""

    @configclass
    class PolicyCfg(FactoryVariantObservationsCfg.PolicyCfg):
        joint_velocity_ratio = ObservationTermCfg(
            func="isaaclab_tasks.contrib.nist.mdp.decision_control:factory_normalized_joint_velocity",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="panda_joint[1-7]")},
        )
        # The actor reads these last two raw features before applying normalization.
        gripper_controller = ObservationTermCfg(
            func="isaaclab_tasks.contrib.nist.mdp.decision_control:factory_gripper_controller_state"
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class FactoryStateRewardsCfg(FactoryVariantRewardsCfg):
    """Penalize arm effort and accepted gripper transitions rather than ignored requests."""

    action_l2 = FactoryVariantRewardsCfg().action_l2.replace(
        func="isaaclab_tasks.contrib.nist.mdp.decision_control:factory_arm_action_l2"
    )
    action_rate_l2 = FactoryVariantRewardsCfg().action_rate_l2.replace(
        func="isaaclab_tasks.contrib.nist.mdp.decision_control:factory_arm_action_rate_l2"
    )
    gripper_switch = RewardTermCfg(
        func="isaaclab_tasks.contrib.nist.mdp.decision_control:FactoryAcceptedGripperSwitch", weight=-4.0e-4
    )


@configclass
class FactoryStateEnvCfg(FactoryVariantEnvCfg):
    """Opt-in state PPO task retaining the vanilla assemblies, reset curriculum and success rules.

    This recipe does not load historical reset banks or change success geometry. It
    provides the control/policy capability without claiming reference-run reproduction.
    """

    class_type: type | str = "isaaclab_tasks.contrib.nist.factory_state_env:FactoryStateEnv"
    observations: FactoryStateObservationsCfg = FactoryStateObservationsCfg()
    actions = RobotActionsCfg().rate_limited_gripper
    rewards: FactoryStateRewardsCfg = FactoryStateRewardsCfg()
