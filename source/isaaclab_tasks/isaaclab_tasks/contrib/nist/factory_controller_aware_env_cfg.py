# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compose controller-aware observations, rate-limited gripper actions, and switch rewards."""

from isaaclab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg, preset

from .config.franka_factory_cfg import FRANKA_ARM_LIMITS, FRANKA_ARM_SCALES, RobotActionsCfg
from .factory_variant_env_cfg import (
    FactoryVariantEnvCfg,
    FactoryVariantEventCfg,
    FactoryVariantObservationsCfg,
    FactoryVariantRewardsCfg,
    FactoryVariantTerminationsCfg,
)


@configclass
class FactoryControllerAwareObservationsCfg(FactoryVariantObservationsCfg):
    """Five-frame privileged state history plus current arm velocity and controller state."""

    @configclass
    class PolicyCfg(FactoryVariantObservationsCfg.PolicyCfg):
        held_asset_in_fixed_asset_frame = preset(
            default=FactoryVariantObservationsCfg.PolicyCfg().held_asset_in_fixed_asset_frame,
            face_independent_nuts=FactoryVariantObservationsCfg.PolicyCfg().held_asset_in_fixed_asset_frame.replace(
                params={
                    **FactoryVariantObservationsCfg.PolicyCfg().held_asset_in_fixed_asset_frame.params,
                    "use_insertion_symmetry": True,
                }
            ),
        )
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(
            clip=(
                (*(FRANKA_ARM_LIMITS[joint][0] / scale for joint, scale in FRANKA_ARM_SCALES.items()), -float("inf")),
                (*(FRANKA_ARM_LIMITS[joint][1] / scale for joint, scale in FRANKA_ARM_SCALES.items()), float("inf")),
            )
        )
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
class FactoryControllerAwareRewardsCfg(FactoryVariantRewardsCfg):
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
class FactoryControllerAwareProgressCfg(PresetCfg):
    """Select the default or symmetry-aware insertion criteria."""

    default = FactoryVariantTerminationsCfg().progress_context
    face_independent_nuts = default.replace(func="isaaclab_tasks.contrib.nist.mdp.terminations:KeypointVariantProgress")


@configclass
class FactoryControllerAwareTerminationsCfg(FactoryVariantTerminationsCfg):
    progress_context = FactoryControllerAwareProgressCfg()


@configclass
class FactoryControllerAwareEventCfg(FactoryVariantEventCfg):
    assembly_variants = preset(
        default=FactoryVariantEventCfg().assembly_variants,
        face_independent_nuts=FactoryVariantEventCfg().assembly_variants.replace(
            params={**FactoryVariantEventCfg().assembly_variants.params, "use_symmetry": True}
        ),
    )


@configclass
class FactoryControllerAwareEnvCfg(FactoryVariantEnvCfg):
    """Controller-aware training variant retaining the vanilla assemblies, resets, and success rules.

    This recipe does not load historical reset banks or change success geometry. It
    uses the standard Gaussian agent recipe without claiming reference-run reproduction.
    """

    observations: FactoryControllerAwareObservationsCfg = FactoryControllerAwareObservationsCfg()
    actions = RobotActionsCfg().rate_limited_gripper
    rewards: FactoryControllerAwareRewardsCfg = FactoryControllerAwareRewardsCfg()
    terminations: FactoryControllerAwareTerminationsCfg = FactoryControllerAwareTerminationsCfg()
    events: FactoryControllerAwareEventCfg = FactoryControllerAwareEventCfg()
