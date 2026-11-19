# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""State-teacher and camera environment recipes, including the state version with no camera."""

import numpy as np
from isaaceye.learning.dino import DEFAULT_CHECKPOINT, DEFAULT_MD5
from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXRendererCfg
from scipy.spatial.transform import Rotation

from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import DistantLightCfg, DomeLightCfg, PreviewSurfaceCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.utils import PresetCfg, preset

from ..assembly_keypoints import NIST_BOARD_CFG
from ..factory_assets_cfg import DOMELIGHT_CFG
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
from ..mdp.lab_panorama import LAB_PANORAMA, LabPanoramaGroundCfg, WarpLabPanoramaRendererCfg
from ..mdp.realistic_lighting import RandomizeRealisticLabLights, spawn_realistic_lab_lights
from ..mdp.terminations import SymmetricVariantProgress
from ..mdp.vision import GraspGatedDinoTokens, UniformDinoTokens, grasp_gated_gaze_angles
from .camera_cfg import (
    D415_DEPTH_CAMERA_CFG,
    D415_FOVEATED_CAMERA_CFG,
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


# Match the direction of Newton Warp's default Z-up light.
_MINIMAL_DISTANT_LIGHT = AssetBaseCfg(
    prim_path="/World/AlphaNistMinimalKey",
    spawn=DistantLightCfg(intensity=1000.0),
    init_state=AssetBaseCfg.InitialStateCfg(
        rot=tuple(Rotation.align_vectors([(-1, 1, -1)], [(0, 0, -1)])[0].as_quat())
    ),
)


_MINIMAL_LAB_DOME = AssetBaseCfg(
    prim_path="/World/AlphaNistLabDome",
    spawn=DomeLightCfg(intensity=1500.0, texture_file=str(LAB_PANORAMA), texture_format="latlong"),
    init_state=AssetBaseCfg.InitialStateCfg(rot=tuple(Rotation.from_euler("z", 9.0, degrees=True).as_quat())),
)


@configclass
class FactoryCameraSceneCfg(FrankaFactoryTrainingSceneCfg):
    depth_eye = None
    mount_board = None
    dome_light = preset(default=DOMELIGHT_CFG, realistic_lab=None)
    minimal_distant_light = preset(default=None, ovrtx_minimal=_MINIMAL_DISTANT_LIGHT)


def _with_camera_renderer_options(camera, *, lab_minimal=False, color=True):
    warp = camera.renderer_cfg
    if isinstance(warp, PresetCfg):
        warp = warp.default
    ovrtx = OVRTXRendererCfg()
    ovrtx_minimal = OVRTXRendererCfg(minimal_shading="full_mdl")
    if lab_minimal:
        render_settings = camera.render_settings
        if color:
            warp = WarpLabPanoramaRendererCfg()
            ovrtx_minimal = ovrtx_minimal.replace(
                class_type="isaaclab_tasks.contrib.nist.mdp.ovrtx_lab_panorama:OVRTXLabPanoramaRenderer",
                enable_shadows=True,
            )
            render_settings = preset(
                default=render_settings,
                ovrtx_minimal={
                    **(render_settings or {}),
                    "omni:rtx:rt:ambientLight:color": ("Color3f", (1.0, 1.0, 1.0)),
                    "omni:rtx:rt:ambientLight:intensity": ("Float", 0.2),
                },
            )
        return camera.replace(
            renderer_cfg=preset(default=warp, newton_warp=warp, ovrtx=ovrtx, ovrtx_minimal=ovrtx_minimal),
            render_settings=render_settings,
        )
    return camera.replace(
        renderer_cfg=preset(
            default=warp, newton_warp=warp, ovrtx=ovrtx, ovrtx_minimal=ovrtx_minimal, realistic_lab=ovrtx
        )
    )


def _with_camera_appearance_options(camera, *, color=True):
    return preset(
        default=_with_camera_renderer_options(camera),
        realistic_lab_minimal=_with_camera_renderer_options(camera, lab_minimal=True, color=color),
    )


@configclass
class FactoryFoveatedSceneCfg(FactoryCameraSceneCfg):
    eye = _with_camera_renderer_options(FOVEATED_CAMERA_CFG)


@configclass
class FactoryUniformSceneCfg(FactoryCameraSceneCfg):
    eye = _with_camera_renderer_options(UNIFORM_SCENE_CAMERA_CFG)


@configclass
class FactoryUniformWristSceneCfg(FactoryUniformSceneCfg):
    wrist_eye = _with_camera_renderer_options(WRIST_CAMERA_CFG)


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
class FactoryCameraEventCfg(FrankaFactoryTrainingEventCfg):
    realistic_lab_lights = preset(
        default=None,
        realistic_lab=EventTerm(
            func=spawn_realistic_lab_lights,
            mode="prestartup",
            params={"panorama_dir": None, "panorama_yaw_deg": 9.0, "panorama_floor": True},
        ),
    )
    randomize_lab_lights = preset(default=None, realistic_lab=EventTerm(func=RandomizeRealisticLabLights, mode="reset"))


@configclass
class FactoryFoveatedEnvCfg(FrankaFactoryStateTeacherEnvCfg):
    """Historical grasp-gated fixed-gaze recipe for existing checkpoints."""

    scene: FactoryFoveatedSceneCfg = FactoryFoveatedSceneCfg(num_envs=64)
    events: FactoryCameraEventCfg = FactoryCameraEventCfg()
    observations: FactoryFixedGazeObservationsCfg = FactoryFixedGazeObservationsCfg()
    num_rerenders_on_reset: int = 1


@configclass
class FactoryFoveatedOracleEnvCfg(FrankaFactoryStateTeacherEnvCfg):
    """Policy-controlled gaze with separate training-only oracle labels."""

    scene: FactoryFoveatedSceneCfg = FactoryFoveatedSceneCfg(num_envs=64)
    events: FactoryCameraEventCfg = FactoryCameraEventCfg()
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
    events: FactoryCameraEventCfg = FactoryCameraEventCfg()
    observations: FactoryCameraObservationsCfg = FactoryCameraObservationsCfg()
    num_rerenders_on_reset: int = 1


def _place_taskboard_on_lab_mat(cfg):
    board = cfg.scene.nistboard
    center_offset = Rotation.from_quat(board.init_state.rot).apply(NIST_BOARD_CFG.nist_board_center.pos)
    board_position = np.asarray(LAB_TASKBOARD_CENTER) - center_offset
    workspace_shift = dict(zip(("x", "y"), (board_position - board.init_state.pos)[:2].tolist(), strict=True))
    board.init_state.pos = tuple(board_position)
    reset = cfg.events.reset_strategies.params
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


def _with_measured_lab(cfg, eye, depth_eye=None):
    """Select the calibrated imager and bench independently in each policy recipe."""
    scene = cfg.scene
    scene.eye = preset(
        default=_with_camera_appearance_options(eye),
        legacy_camera=_with_camera_appearance_options(scene.eye),
    )
    if getattr(scene, "wrist_eye", None) is not None:
        scene.wrist_eye = _with_camera_appearance_options(scene.wrist_eye)
    if depth_eye is not None:
        scene.depth_eye = preset(default=_with_camera_appearance_options(depth_eye, color=False), legacy_camera=None)
    legacy_scene = scene.copy()
    legacy_resets = cfg.events.reset_strategies.copy()
    scene.ground = LAB_GROUND_CFG.copy()
    scene.table = LAB_TABLE_CFG.copy()
    scene.mount_board = LAB_MOUNT_BOARD_CFG.copy()
    _place_taskboard_on_lab_mat(cfg)
    for layout in (scene, legacy_scene):
        ground = layout.ground
        layout.ground = preset(
            default=ground,
            realistic_lab=ground,
            realistic_lab_minimal=ground.replace(
                spawn=LabPanoramaGroundCfg(
                    usd_path=ground.spawn.usd_path,
                    size=ground.spawn.size,
                    color=ground.spawn.color,
                    physics_material=ground.spawn.physics_material,
                )
            ),
        )
        layout.dome_light = preset(
            default=layout.dome_light,
            realistic_lab_minimal=preset(default=None, ovrtx=_MINIMAL_LAB_DOME),
        )
        layout.minimal_distant_light = preset(
            default=layout.minimal_distant_light,
            realistic_lab_minimal=preset(
                default=None, ovrtx=_MINIMAL_DISTANT_LIGHT, ovrtx_minimal=_MINIMAL_DISTANT_LIGHT
            ),
        )
    cfg.scene = preset(default=scene, legacy_scene=legacy_scene)
    cfg.events.reset_strategies = preset(default=cfg.events.reset_strategies, legacy_scene=legacy_resets)
    return cfg


@configclass
class FactoryCameraEnvCfg(PresetCfg):
    foveated = _with_measured_lab(FactoryFoveatedOracleEnvCfg(), D415_FOVEATED_CAMERA_CFG)
    uniform_scene = _with_measured_lab(FactoryUniformSceneEnvCfg(), D415_SCENE_CAMERA_CFG, D415_DEPTH_CAMERA_CFG)
    uniform_wrist_scene = _with_measured_lab(
        FactoryUniformWristSceneEnvCfg(), D415_SCENE_CAMERA_CFG, D415_DEPTH_CAMERA_CFG
    )
    # Keep the previously released uniform D415 preset spelling.
    scene_v2 = uniform_scene
    default = foveated
