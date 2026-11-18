# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Compose camera scenes and observations onto the compact Franka assembly task."""

from isaaceye.learning.dino import DEFAULT_CHECKPOINT, DEFAULT_MD5

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.utils import PresetCfg

from ..factory_variant_env_cfg import FactoryVariantObservationsCfg
from ..mdp.gaze import (
    LearnedGazeDinoTokens,
    NistGazeActionCfg,
    commanded_gaze_angles,
    grasp_gated_oracle_labels,
    motor_action_l2,
    motor_action_rate_l2,
    motor_last_action,
)
from ..mdp.vision import GraspGatedDinoTokens, UniformDinoTokens, grasp_gated_gaze_angles
from .camera_cfg import FOVEATED_CAMERA_CFG, UNIFORM_SCENE_CAMERA_CFG, WRIST_CAMERA_CFG
from .franka_factory_cfg import FrankaActionsCfg
from .franka_factory_training_env_cfg import FrankaFactoryTrainingEnvCfg, FrankaFactoryTrainingSceneCfg


@configclass
class FactoryFoveatedSceneCfg(FrankaFactoryTrainingSceneCfg):
    eye = FOVEATED_CAMERA_CFG


@configclass
class FactoryUniformSceneCfg(FrankaFactoryTrainingSceneCfg):
    eye = UNIFORM_SCENE_CAMERA_CFG


@configclass
class FactoryUniformWristSceneCfg(FactoryUniformSceneCfg):
    wrist_eye = WRIST_CAMERA_CFG


@configclass
class FactoryCameraObservationsCfg(FactoryVariantObservationsCfg):
    @configclass
    class VisionCfg(ObsGroup):
        tokens = ObsTerm(
            func=UniformDinoTokens,
            params={
                "reference": DEFAULT_CHECKPOINT,
                "checksum": DEFAULT_MD5,
                "batch_size": 128,
                "camera_names": ("eye",),
            },
        )
        concatenate_dim = 0
        enable_corruption = False

    @configclass
    class ProprioCfg(ObsGroup):
        end_effector_vel_lin_ang_b = FactoryVariantObservationsCfg.PolicyCfg().end_effector_vel_lin_ang_b.replace(
            history_length=0
        )
        joint_pos = FactoryVariantObservationsCfg.PolicyCfg().joint_pos.replace(history_length=0)
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(history_length=0)
        gaze = None
        enable_corruption = False

    vision: VisionCfg = VisionCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryFixedGazeObservationsCfg(FactoryCameraObservationsCfg):
    @configclass
    class VisionCfg(FactoryCameraObservationsCfg.VisionCfg):
        tokens = ObsTerm(
            func=GraspGatedDinoTokens,
            params={"reference": DEFAULT_CHECKPOINT, "checksum": DEFAULT_MD5, "batch_size": 128},
        )

    @configclass
    class ProprioCfg(FactoryCameraObservationsCfg.ProprioCfg):
        gaze = ObsTerm(func=grasp_gated_gaze_angles)

    vision: VisionCfg = VisionCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryGazeActionsCfg(FrankaActionsCfg):
    gaze = NistGazeActionCfg()


@configclass
class FactoryFoveatedObservationsCfg(FactoryFixedGazeObservationsCfg):
    @configclass
    class VisionCfg(FactoryFixedGazeObservationsCfg.VisionCfg):
        tokens = FactoryFixedGazeObservationsCfg.VisionCfg().tokens.replace(func=LearnedGazeDinoTokens)

    @configclass
    class ProprioCfg(FactoryFixedGazeObservationsCfg.ProprioCfg):
        gaze = ObsTerm(func=commanded_gaze_angles)
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(
            history_length=0, func=motor_last_action
        )

    @configclass
    class PolicyCfg(FactoryVariantObservationsCfg.PolicyCfg):
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action.replace(func=motor_last_action)

    @configclass
    class OracleCfg(ObsGroup):
        labels = ObsTerm(func=grasp_gated_oracle_labels)
        enable_corruption = False

    vision: VisionCfg = VisionCfg()
    proprio: ProprioCfg = ProprioCfg()
    policy: PolicyCfg = PolicyCfg()
    oracle: OracleCfg = OracleCfg()


@configclass
class FactoryFoveatedEnvCfg(FrankaFactoryTrainingEnvCfg):
    """Historical grasp-gated fixed-gaze recipe for existing checkpoints."""

    scene: FactoryFoveatedSceneCfg = FactoryFoveatedSceneCfg(num_envs=64)
    observations: FactoryFixedGazeObservationsCfg = FactoryFixedGazeObservationsCfg()
    num_rerenders_on_reset: int = 1


@configclass
class FactoryFoveatedOracleEnvCfg(FrankaFactoryTrainingEnvCfg):
    """Policy-controlled gaze with separate training-only oracle labels."""

    scene: FactoryFoveatedSceneCfg = FactoryFoveatedSceneCfg(num_envs=64)
    observations: FactoryFoveatedObservationsCfg = FactoryFoveatedObservationsCfg()
    actions: FactoryGazeActionsCfg = FactoryGazeActionsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.action_l2.func = motor_action_l2
        self.rewards.action_rate_l2.func = motor_action_rate_l2


@configclass
class FactoryUniformSceneEnvCfg(FrankaFactoryTrainingEnvCfg):
    scene: FactoryUniformSceneCfg = FactoryUniformSceneCfg(num_envs=64)
    observations: FactoryCameraObservationsCfg = FactoryCameraObservationsCfg()
    num_rerenders_on_reset: int = 1


@configclass
class FactoryUniformWristSceneEnvCfg(FactoryUniformSceneEnvCfg):
    scene: FactoryUniformWristSceneCfg = FactoryUniformWristSceneCfg(num_envs=64)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations.vision.tokens.params["camera_names"] = ("eye", "wrist_eye")


@configclass
class FactoryCameraEnvCfg(PresetCfg):
    foveated = FactoryFoveatedOracleEnvCfg()
    uniform_scene = FactoryUniformSceneEnvCfg()
    uniform_wrist_scene = FactoryUniformWristSceneEnvCfg()
    default = foveated
