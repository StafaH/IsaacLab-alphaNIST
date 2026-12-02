# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in full-NIST shared-decoder recipes, without checkpoint continuation hooks."""

from isaaclab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass

from .assembly_variants import DEFAULT_ASSEMBLY_VARIANT_NAMES
from .config.franka_factory_cfg import FrankaActionsCfg
from .factory_depth_env_cfg import FactoryDepthObservationsCfg, FactoryDepthSceneCfg
from .factory_symmetry_env_cfg import FactorySymmetryEnvCfg, FactorySymmetryObservationsCfg
from .factory_variant_env_cfg import FactoryVariantObservationsCfg
from .mdp.decision_control import (
    FACTORY_DECISION_ACTION_CAPS,
    FactoryAcceptedGripperSwitch,
    factory_arm_action_l2,
    factory_arm_action_rate_l2,
    factory_gripper_controller_state,
    factory_normalized_joint_velocity,
)
from .mdp.terminations import asset_symmetry_progress_context
from .utils import BetaSamplingStrategyCfg, SamplerCfg

FACTORY_SHARED_RESET_PHASES = (
    "grasped_near_goal",
    "start_near_assembled",
    "start_assembled",
    "start_grasped",
    "start_near_grasped",
    "start_pick",
    "start_random",
)
"""Reset-label order stored in the historical full-NIST banks."""


@configclass
class FactorySharedSymmetryObservationsCfg(FactorySymmetryObservationsCfg):
    """Structured privileged geometry and two deployment-available wrist images."""

    proprio = FactoryDepthObservationsCfg.ProprioCfg()
    wrist_depth_1 = FactoryDepthObservationsCfg.WristDepth1Cfg()
    wrist_depth_2 = FactoryDepthObservationsCfg.WristDepth2Cfg()


@configclass
class FactorySharedDecisionObservationsCfg(FactoryVariantObservationsCfg):
    """Flat privileged geometry and proprioception including controller state."""

    @configclass
    class PolicyCfg(FactoryVariantObservationsCfg.PolicyCfg):
        joint_velocity_ratio = ObservationTermCfg(
            func=factory_normalized_joint_velocity,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="panda_joint[1-7]")},
        )
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    @configclass
    class ProprioCfg(FactoryDepthObservationsCfg.ProprioCfg):
        joint_velocity_ratio = ObservationTermCfg(
            func=factory_normalized_joint_velocity,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="panda_joint[1-7]")},
        )
        # The decision-aware distribution reads these last two, unnormalized values.
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    policy: PolicyCfg = PolicyCfg()
    proprio: ProprioCfg = ProprioCfg()
    wrist_depth_1 = FactoryDepthObservationsCfg.WristDepth1Cfg()
    wrist_depth_2 = FactoryDepthObservationsCfg.WristDepth2Cfg()


@configclass
class FactorySharedSymmetryEnvCfg(FactorySymmetryEnvCfg):
    """October-style full-NIST geometry and depth inputs with the original control interface.

    Historical reset banks are external artifacts. ``reset_bank_root`` selects the directory
    containing ``rank_00`` through ``rank_15``; every four global ranks share one source bank.
    With no root, the existing reset accumulator generates a new bank, which is not an exact
    reconstruction of either historical bank distribution.
    """

    scene: FactoryDepthSceneCfg = FactoryDepthSceneCfg()
    observations: FactorySharedSymmetryObservationsCfg = FactorySharedSymmetryObservationsCfg()
    gear_symmetry: bool = True
    nut_symmetry: str | None = "identity"
    reset_bank_root: str | None = None
    reset_bank_ranks_per_file: int = 4
    reset_bank_filename: str = "train_bank.pt"
    reset_bank_manifest: str = "bank_manifest.json"
    action_caps: tuple[float, ...] | None = None
    """Optional symmetric command limits in policy units, applied before manager processing."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions = FrankaActionsCfg()
        self.actions.gripper_action.control_hz = 1.0
        for name in ("wrist_camera_1", "wrist_camera_2"):
            camera = getattr(self.scene, name)
            camera.width = camera.height = 128
        self.events.assembly_variants.params["variant_names"] = list(DEFAULT_ASSEMBLY_VARIANT_NAMES)
        self.observations.perception.scene_point_cloud.params["held_num_points"] = 1920
        self.terminations.progress_context.params["nut_seating_target"] = "legacy_depth"
        reset = self.events.reset_strategies.params
        choice = reset["reset_term"].params["terms"]["reset_strategies"].params
        choice["terms"] = {name: choice["terms"][name] for name in FACTORY_SHARED_RESET_PHASES}
        reset.update(
            reset_assets=["fixed_asset", "held_asset", "nistboard", "robot"],
            uniform_cell_mix=0.0,
            joint_cell_balance=False,
            reset_label_weights=None,
            sampling=SamplerCfg(
                strategies=[
                    BetaSamplingStrategyCfg(weight=1.0, target=0.66, kappa=1.0, success_rate_bind="success_rates")
                ],
                eps=0.0001,
            ),
        )


@configclass
class FactorySharedDecisionEnvCfg(FactorySharedSymmetryEnvCfg):
    """November-style observations, caps, full-range resets and decision-aware rewards."""

    # The parent config initializes symmetry-specific observations before this recipe replaces them.
    reset_bank_filename: str = "flip_train_bank.pt"
    reset_bank_manifest: str = "flip_manifest.json"
    action_caps: tuple[float, ...] | None = FACTORY_DECISION_ACTION_CAPS

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = FactorySharedDecisionObservationsCfg()
        self.observations.policy.held_asset_in_fixed_asset_frame.params["context"] = "assembly_variants"
        self.terminations.progress_context.func = asset_symmetry_progress_context
        self.terminations.progress_context.params = {
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "success_threshold": 0.001,
            "position_tolerance": 0.002,
        }
        reset = self.events.reset_strategies.params
        reset["uniform_cell_mix"] = 0.2
        reset["reset_assets"] = ["nistboard", "fixed_asset", "held_asset", "robot"]
        pick = reset["reset_term"].params["terms"]["reset_strategies"].params["terms"]["start_pick"].params["terms"]
        pick["reset_held_asset"].params["drop_term"].params["pose_range"].update(x=(0.0, 0.5), y=(-0.5, 0.5))
        pick["grasp_held_asset"].params.update(flexible_angle=False, open_gripper=False)
        self.rewards.action_l2.func = factory_arm_action_l2
        self.rewards.action_rate_l2.func = factory_arm_action_rate_l2
        self.rewards.gripper_switch = RewardTermCfg(func=FactoryAcceptedGripperSwitch, weight=-4.0e-4)


@configclass
class FactorySharedFourAssetBetaEnvCfg(FactorySharedDecisionEnvCfg):
    """Four 12/16 mm rod/peg assemblies with one endpoint-paired source bank per rank."""

    reset_bank_ranks_per_file: int = 1
    reset_bank_filename: str = "train_bank.pt"
    reset_bank_manifest: str = "manifest.json"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.events.assembly_variants.params["variant_names"] = [
            "rod_insert_12mm",
            "rod_insert_16mm",
            "peg_insert_12mm",
            "peg_insert_16mm",
        ]
