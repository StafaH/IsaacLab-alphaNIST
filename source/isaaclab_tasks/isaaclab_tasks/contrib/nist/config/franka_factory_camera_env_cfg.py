# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Compose the camera-free state teacher and all camera variants in one configuration root."""

from dataclasses import field
from functools import partial

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.utils import PresetCfg

from ..assembly_keypoints import NIST_BOARD_CFG
from ..factory_variant_env_cfg import (
    FactoryVariantEnvCfg,
    FactoryVariantEventCfg,
    FactoryVariantObservationsCfg,
    FactoryVariantTerminationsCfg,
)
from ..factory_variant_scene_cfg import FactoryVariantSceneCfg
from ..mdp.actions_cfg import NistGazeActionCfg
from ..mdp.grasp import GraspFixationContext, update_grasp_fixation
from ..mdp.terminations import SymmetricVariantProgress
from .franka_factory_cfg import FrankaActionsCfg


@configclass
class FrankaFactoryTrainingSceneCfg(FactoryVariantSceneCfg):
    eye = None
    left_finger_target_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*panda_leftfinger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/HeldAsset/.*"],
        history_length=1,
        update_period=0.0,
    )
    right_finger_target_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*panda_rightfinger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/HeldAsset/.*"],
        history_length=1,
        update_period=0.0,
    )


@configclass
class FrankaFactoryTrainingEventCfg(FactoryVariantEventCfg):
    grasp_fixation = EventTerm(
        func=GraspFixationContext, mode="startup", params={"force_threshold": 0.05, "confirmation_steps": 2}
    )


@configclass
class FrankaFactoryTrainingTerminationsCfg(FactoryVariantTerminationsCfg):
    grasp_fixation = DoneTerm(func=update_grasp_fixation)


@configclass
class FrankaFactoryTrainingEnvCfg(FactoryVariantEnvCfg):
    scene: FrankaFactoryTrainingSceneCfg = FrankaFactoryTrainingSceneCfg(num_envs=64)
    events: FrankaFactoryTrainingEventCfg = FrankaFactoryTrainingEventCfg()
    terminations: FrankaFactoryTrainingTerminationsCfg = FrankaFactoryTrainingTerminationsCfg()
    num_rerenders_on_reset: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        self.terminations.progress_context.func = SymmetricVariantProgress
        # Place the board's center, accounting for its authored half-turn.
        board = self.scene.nistboard
        center_offset = Rotation.from_quat(board.init_state.rot).apply(NIST_BOARD_CFG.nist_board_center.pos)
        board.init_state.pos = tuple(np.asarray((0.65, 0.0, 0.0206)) - center_offset)
        # Keep task appearance in configuration; shared USD spawning owns material binding.
        appearances = (
            ("table", (0.36, 0.32, 0.27)),
            ("nistboard", (0.15, 0.18, 0.22)),
            ("fixed_asset", (0.03, 0.42, 0.8)),
            ("held_asset", (1.0, 0.20, 0.025)),
        )
        for name, color in appearances:
            spawn = getattr(self.scene, name).spawn
            spawners = spawn.assets_cfg if name in ("fixed_asset", "held_asset") else (spawn,)
            for source in spawners:
                source.visual_material = PreviewSurfaceCfg(diffuse_color=color, roughness=0.8)
        reset = self.events.reset_strategies.params
        reset["state_table_size"] = 2000
        terms = reset["reset_term"].params["terms"]
        # Zero perturbation preserves the nominal central board pose for every variant.
        terms["reset_fixed_asset"].params["pose_range"] = {}
        for choice in terms["reset_strategies"].params["terms"].values():
            held = choice.params["terms"].get("reset_held_asset")
            if held is None:
                continue
            params = held.params.get("drop_term", held).params
            if "pose_range" in params:
                params["pose_range"].update(x=(0.48, 0.8), y=(-0.15, 0.15), z=(0.035, 0.15))
        reset["acceptance_conditions"]["object_in_bound"].params["in_bound_range"] = {
            "x": (0.43, 0.87),
            "y": (-0.22, 0.22),
            "z": (-0.02, 0.3),
        }


# Defer camera rigs and visual observation groups so the state recipe needs no visual dependencies.
@configclass
class FactoryFoveatedSceneCfg(FrankaFactoryTrainingSceneCfg):
    def __post_init__(self) -> None:
        from .camera_cfg import FOVEATED_CAMERA_CFG

        if self.eye is None:
            self.eye = FOVEATED_CAMERA_CFG.copy()


@configclass
class FactoryUniformSceneCfg(FrankaFactoryTrainingSceneCfg):
    def __post_init__(self) -> None:
        from .camera_cfg import UNIFORM_SCENE_CAMERA_CFG

        if self.eye is None:
            self.eye = UNIFORM_SCENE_CAMERA_CFG.copy()


@configclass
class FactoryUniformWristSceneCfg(FactoryUniformSceneCfg):
    wrist_eye = None

    def __post_init__(self) -> None:
        super().__post_init__()
        from .camera_cfg import WRIST_CAMERA_CFG

        if self.wrist_eye is None:
            self.wrist_eye = WRIST_CAMERA_CFG.copy()


@configclass
class FactoryCameraObservationsCfg(FactoryVariantObservationsCfg):
    @configclass
    class VisionCfg(ObsGroup):
        tokens = ObsTerm(
            func="isaaclab_tasks.contrib.nist.mdp.vision:UniformDinoTokens",
            params={
                "batch_size": 128,
                "camera_names": ("eye",),
            },
        )
        concatenate_dim = 0
        enable_corruption = False

        def __post_init__(self) -> None:
            from isaaceye.learning.dino import DEFAULT_CHECKPOINT, DEFAULT_MD5

            self.tokens.params.setdefault("reference", DEFAULT_CHECKPOINT)
            self.tokens.params.setdefault("checksum", DEFAULT_MD5)

    @configclass
    class ProprioCfg(ObsGroup):
        end_effector_vel_lin_ang_b = FactoryVariantObservationsCfg.PolicyCfg().end_effector_vel_lin_ang_b.replace(
            history_length=0
        )
        joint_pos = FactoryVariantObservationsCfg.PolicyCfg().joint_pos.replace(history_length=0)
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(history_length=0)
        gaze = None
        enable_corruption = False

    vision: VisionCfg = field(default_factory=VisionCfg)
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryFixedGazeObservationsCfg(FactoryCameraObservationsCfg):
    @configclass
    class VisionCfg(FactoryCameraObservationsCfg.VisionCfg):
        tokens = ObsTerm(
            func="isaaclab_tasks.contrib.nist.mdp.vision:GraspGatedDinoTokens",
            params={"batch_size": 128},
        )

    @configclass
    class ProprioCfg(FactoryCameraObservationsCfg.ProprioCfg):
        gaze = ObsTerm(func="isaaclab_tasks.contrib.nist.mdp.vision:grasp_gated_gaze_angles")

    vision: VisionCfg = field(default_factory=VisionCfg)
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryGazeActionsCfg(FrankaActionsCfg):
    gaze = NistGazeActionCfg()


@configclass
class FactoryFoveatedObservationsCfg(FactoryFixedGazeObservationsCfg):
    @configclass
    class VisionCfg(FactoryFixedGazeObservationsCfg.VisionCfg):
        tokens = ObsTerm(func="isaaclab_tasks.contrib.nist.mdp.gaze:LearnedGazeDinoTokens", params={"batch_size": 128})

    @configclass
    class ProprioCfg(FactoryFixedGazeObservationsCfg.ProprioCfg):
        gaze = ObsTerm(func="isaaclab_tasks.contrib.nist.mdp.gaze:commanded_gaze_angles")
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(
            history_length=0, func="isaaclab_tasks.contrib.nist.mdp.gaze:motor_last_action"
        )

    @configclass
    class PolicyCfg(FactoryVariantObservationsCfg.PolicyCfg):
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(
            func="isaaclab_tasks.contrib.nist.mdp.gaze:motor_last_action"
        )

    @configclass
    class OracleCfg(ObsGroup):
        labels = ObsTerm(func="isaaclab_tasks.contrib.nist.mdp.gaze:grasp_gated_oracle_labels")
        enable_corruption = False

    vision: VisionCfg = field(default_factory=VisionCfg)
    proprio: ProprioCfg = ProprioCfg()
    policy: PolicyCfg = PolicyCfg()
    oracle: OracleCfg = OracleCfg()


@configclass
class FactoryFoveatedEnvCfg(FrankaFactoryTrainingEnvCfg):
    """Historical grasp-gated fixed-gaze recipe for existing checkpoints."""

    scene: FactoryFoveatedSceneCfg = field(default_factory=partial(FactoryFoveatedSceneCfg, num_envs=64))
    observations: FactoryFixedGazeObservationsCfg = field(default_factory=FactoryFixedGazeObservationsCfg)
    num_rerenders_on_reset: int = 1


@configclass
class FactoryFoveatedOracleEnvCfg(FrankaFactoryTrainingEnvCfg):
    """Policy-controlled gaze with separate training-only oracle labels."""

    scene: FactoryFoveatedSceneCfg = field(default_factory=partial(FactoryFoveatedSceneCfg, num_envs=64))
    observations: FactoryFoveatedObservationsCfg = field(default_factory=FactoryFoveatedObservationsCfg)
    actions: FactoryGazeActionsCfg = FactoryGazeActionsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        from ..mdp.gaze import motor_action_l2, motor_action_rate_l2

        self.rewards.action_l2.func = motor_action_l2
        self.rewards.action_rate_l2.func = motor_action_rate_l2


@configclass
class FactoryUniformSceneEnvCfg(FrankaFactoryTrainingEnvCfg):
    scene: FactoryUniformSceneCfg = field(default_factory=partial(FactoryUniformSceneCfg, num_envs=64))
    observations: FactoryCameraObservationsCfg = field(default_factory=FactoryCameraObservationsCfg)
    num_rerenders_on_reset: int = 1


@configclass
class FactoryUniformWristSceneEnvCfg(FactoryUniformSceneEnvCfg):
    scene: FactoryUniformWristSceneCfg = field(default_factory=partial(FactoryUniformWristSceneCfg, num_envs=64))

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations.vision.tokens.params["camera_names"] = ("eye", "wrist_eye")


@configclass
class FactoryCameraEnvCfg(PresetCfg):
    foveated: FactoryFoveatedOracleEnvCfg = field(default_factory=FactoryFoveatedOracleEnvCfg)
    uniform_scene: FactoryUniformSceneEnvCfg = field(default_factory=FactoryUniformSceneEnvCfg)
    uniform_wrist_scene: FactoryUniformWristSceneEnvCfg = field(default_factory=FactoryUniformWristSceneEnvCfg)
    default: FactoryFoveatedOracleEnvCfg = field(default_factory=FactoryFoveatedOracleEnvCfg)
