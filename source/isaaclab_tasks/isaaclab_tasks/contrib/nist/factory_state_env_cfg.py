# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Camera-free Factory state policy with controller-aware observations and rewards."""

from isaaclab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg

from .config.franka_factory_cfg import RobotActionsCfg
from .factory_variant_env_cfg import (
    FactoryVariantEnvCfg,
    FactoryVariantObservationsCfg,
    FactoryVariantRewardsCfg,
    FactoryVariantTerminationsCfg,
)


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
class FactoryStateProgressCfg(PresetCfg):
    """Keep vanilla progress by default; explicitly select face-independent seating."""

    default = FactoryVariantTerminationsCfg().progress_context
    face_independent_nuts = default.replace(
        func="isaaclab_tasks.contrib.nist.mdp.terminations:SymmetricVariantProgress",
        params={
            **default.params,
            "nut_seating": True,
            "nut_position_tolerance": 0.0005,
            "nut_penetration_tolerance": 0.0005,
        },
    )


@configclass
class FactoryStateTerminationsCfg(FactoryVariantTerminationsCfg):
    """State-task progress choices sharing the existing success termination."""

    progress_context = FactoryStateProgressCfg()


@configclass
class FactoryStateEnvCfg(FactoryVariantEnvCfg):
    """State PPO task retaining vanilla assemblies, reset curriculum and default success rules.

    ``presets=face_independent_nuts`` selects bounded nut seating and the existing
    equivalent-end insertion criteria. Historical reset banks are not required.
    """

    class_type: type | str = "isaaclab_tasks.contrib.nist.factory_state_env:FactoryStateEnv"
    observations: FactoryStateObservationsCfg = FactoryStateObservationsCfg()
    actions = RobotActionsCfg().rate_limited_gripper
    rewards: FactoryStateRewardsCfg = FactoryStateRewardsCfg()
    terminations: FactoryStateTerminationsCfg = FactoryStateTerminationsCfg()
