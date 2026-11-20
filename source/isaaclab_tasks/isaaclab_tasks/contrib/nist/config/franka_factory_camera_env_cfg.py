# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""State-teacher and camera environment recipes, including the state version with no camera."""

import numpy as np
from isaaceye.learning.dino import DEFAULT_CHECKPOINT, DEFAULT_MD5
from scipy.spatial.transform import Rotation

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.utils import PresetCfg

from ..assembly_keypoints import NIST_BOARD_CFG
from ..factory_assets_cfg import NIST_BOARD_TOP_HEIGHT
from ..factory_variant_env_cfg import (
    FactoryVariantEnvCfg,
    FactoryVariantEventCfg,
    FactoryVariantObservationsCfg,
    FactoryVariantTerminationsCfg,
)
from ..factory_variant_scene_cfg import FactoryVariantSceneCfg
from ..mdp.actions_cfg import NistGazeActionCfg
from ..mdp.gaze import (
    LearnedGazeDinoTokens,
    commanded_gaze_angles,
    grasp_gated_oracle_labels,
    motor_action_l2,
    motor_action_rate_l2,
    motor_last_action,
)
from ..mdp.grasp import GraspFixationContext, update_grasp_fixation
from ..mdp.terminations import SymmetricVariantProgress
from ..mdp.vision import GraspGatedDinoTokens, UniformDinoTokens, grasp_gated_gaze_angles
from .camera_cfg import (
    D415_DEPTH_CAMERA_CFG,
    D415_SCENE_CAMERA_CFG,
    FOVEATED_CAMERA_CFG,
    UNIFORM_SCENE_CAMERA_CFG,
    WRIST_CAMERA_CFG,
)
from .franka_factory_cfg import FrankaActionsCfg
from .lab_bench_cfg import LAB_GROUND_CFG, LAB_MOUNT_BOARD_CFG, LAB_TABLE_CFG, LAB_TASKBOARD_CENTER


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
class FrankaFactoryStateTeacherEnvCfg(FactoryVariantEnvCfg):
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
        board.init_state.pos = tuple(np.asarray((0.65, 0.0, NIST_BOARD_TOP_HEIGHT)) - center_offset)
        # Keep task appearance in configuration; shared USD spawning owns material binding. The NIST board keeps
        # the measured materials authored in its USD (white acrylic plate, MDF backstop, posts, sticker).
        appearances = (
            ("table", (0.36, 0.32, 0.27)),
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


@configclass
class FactoryFoveatedSceneCfg(FrankaFactoryTrainingSceneCfg):
    eye = FOVEATED_CAMERA_CFG


@configclass
class FactoryUniformSceneCfg(FrankaFactoryTrainingSceneCfg):
    eye = UNIFORM_SCENE_CAMERA_CFG


@configclass
class FactorySceneV2Cfg(FactoryUniformSceneCfg):
    eye = D415_SCENE_CAMERA_CFG
    depth_eye = D415_DEPTH_CAMERA_CFG
    ground = LAB_GROUND_CFG
    table = LAB_TABLE_CFG
    mount_board = LAB_MOUNT_BOARD_CFG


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
class FactoryFoveatedEnvCfg(FrankaFactoryStateTeacherEnvCfg):
    """Historical grasp-gated fixed-gaze recipe for existing checkpoints."""

    scene: FactoryFoveatedSceneCfg = FactoryFoveatedSceneCfg(num_envs=64)
    observations: FactoryFixedGazeObservationsCfg = FactoryFixedGazeObservationsCfg()
    num_rerenders_on_reset: int = 1


@configclass
class FactoryFoveatedOracleEnvCfg(FrankaFactoryStateTeacherEnvCfg):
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
class FactoryUniformSceneEnvCfg(FrankaFactoryStateTeacherEnvCfg):
    scene: FactoryUniformSceneCfg = FactoryUniformSceneCfg(num_envs=64)
    observations: FactoryCameraObservationsCfg = FactoryCameraObservationsCfg()
    num_rerenders_on_reset: int = 1


@configclass
class FactorySceneV2EnvCfg(FactoryUniformSceneEnvCfg):
    scene: FactorySceneV2Cfg = FactorySceneV2Cfg(num_envs=64)

    def __post_init__(self) -> None:
        super().__post_init__()
        board = self.scene.nistboard
        center_offset = Rotation.from_quat(board.init_state.rot).apply(NIST_BOARD_CFG.nist_board_center.pos)
        board_position = np.asarray(LAB_TASKBOARD_CENTER) - center_offset
        workspace_shift = dict(zip(("x", "y"), (board_position - board.init_state.pos)[:2].tolist(), strict=True))
        board.init_state.pos = tuple(board_position)
        reset = self.events.reset_strategies.params
        choices = reset["reset_term"].params["terms"]["reset_strategies"].params["terms"]
        for choice in choices.values():
            held = choice.params["terms"].get("reset_held_asset")
            if held is not None:
                pose_range = held.params.get("drop_term", held).params.get("pose_range")
                if pose_range is not None:
                    for axis, shift in workspace_shift.items():
                        pose_range[axis] = tuple(shift + edge for edge in pose_range[axis])
        conditions = reset["acceptance_conditions"]
        limits = conditions["object_in_bound"].params["in_bound_range"]
        for axis, shift in workspace_shift.items():
            limits[axis] = tuple(shift + edge for edge in limits[axis])
        for name in ("object_collision_free", "robot_collision_free"):
            conditions[name].obstacle_cfgs.append(SceneEntityCfg("mount_board"))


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
    scene_v2 = FactorySceneV2EnvCfg()
    default = foveated
