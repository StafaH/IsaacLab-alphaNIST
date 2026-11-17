# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Monocular NIST assembly with grasp-gated fixation and compact resets."""

import numpy as np
from isaaceye.learning.dino import DEFAULT_CHECKPOINT, DEFAULT_MD5
from isaaceye.sensors import FoveatedTiledCameraCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from scipy.spatial.transform import Rotation

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.sim import PinholeCameraCfg, PreviewSurfaceCfg
from isaaclab.sim.utils import clone
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.nist.assembly_keypoints import NIST_BOARD_CFG
from isaaclab_tasks.contrib.nist.factory_variant_env_cfg import (
    FactoryVariantEnvCfg,
    FactoryVariantEventCfg,
    FactoryVariantObservationsCfg,
    FactoryVariantTerminationsCfg,
)
from isaaclab_tasks.contrib.nist.factory_variant_scene_cfg import FactoryVariantSceneCfg

from .observations import (
    GraspFixationContext,
    GraspGatedDinoTokens,
    grasp_gated_gaze_angles,
    update_grasp_fixation,
)
from .progress import SymmetricVariantProgress

# Basler daA1920-160uc / CIL926 raw lens, measured 2026-09-22 in Dex.
# Intrinsics source: robot-control config/basler/rizon_sharpa_basler_center.yaml,
# SHA256 1d879865b245b03992dd8064182165001fa4e2d93bac06819c9fb071988d7d49.
# Only lens calibration is reused; the mounting pose below belongs to NIST.
BASLER_CALIBRATION = {
    "model": "fisheye",
    "image_size": (1200, 1920),
    "intrinsics": (712.731686803, 711.969733755, 965.703518882, 579.259500623),
    "distortion": (0.000073869126, -0.003871958121, 0.001958585313, -0.000450310583),
    "max_angle_deg": 95.0,
}
# Approved live Viser mount, 2026-10-26; fixation rotates the virtual camera.
CAMERA_POSITION = (0.952871924375799, -0.002001776845551276, 0.3182413508917759)
CAMERA_ROTATION = (
    -0.3217449594376054,
    -0.3209725866355661,
    -0.6291064064246196,
    -0.6306202574453736,
)


def camera_rotation() -> tuple[float, float, float, float]:
    """Return the fixed optical mount's OpenGL XYZW orientation."""
    return CAMERA_ROTATION


@clone
def _spawn_nist_colored_asset(prim_path, cfg, **kwargs):
    """Bind the task appearance on source geometry before native replication."""
    from pxr import UsdShade

    from isaaclab.sim import spawn_from_usd, spawn_preview_surface

    prim = spawn_from_usd(prim_path, cfg.replace(visual_material=None), **kwargs)
    stage = prim.GetStage()
    if not stage.GetPrimAtPath(cfg.visual_material_path):
        spawn_preview_surface(cfg.visual_material_path, cfg.visual_material)
    material = UsdShade.Material.Get(stage, cfg.visual_material_path)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    return prim


@configclass
class FactoryFoveatedSceneCfg(FactoryVariantSceneCfg):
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
    eye = FoveatedTiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/SceneEye",
        renderer_cfg=NewtonWarpRendererCfg(
            class_type="isaaclab_tasks.contrib.nist.foveated.newton_rendering:NistVariantNewtonRenderer",
            enable_textures=False,
            max_distance=5.0,
        ),
        data_types=["rgb"],
        spawn=PinholeCameraCfg(clipping_range=(0.01, 5.0)),
        offset=CameraCfg.OffsetCfg(pos=CAMERA_POSITION, rot=camera_rotation(), convention="opengl"),
        foveated_res=128,
        foveated_style="warped_cartesian_as_grid",
        ndc_layout="native_grid",
        field_geometry="spherical",
        projection="fisheye_equidistant",
        camera_calibration=BASLER_CALIBRATION,
        cmf_a=0.0075,
        radius_norm=2.0,
        fixed_software_fov=True,
        software_fov_image_height=1200,
        software_fov_image_width=1920,
        retinal_window_reference_side="short",
        update_period=0.0,
    )


@configclass
class FactoryFoveatedObservationsCfg(FactoryVariantObservationsCfg):
    @configclass
    class VisionCfg(ObsGroup):
        tokens = ObsTerm(
            func=GraspGatedDinoTokens,
            params={"reference": DEFAULT_CHECKPOINT, "checksum": DEFAULT_MD5, "batch_size": 128},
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
        gaze = ObsTerm(func=grasp_gated_gaze_angles)
        enable_corruption = False

    # Keep teacher groups exactly as trained; student groups have no state history.
    vision: VisionCfg = VisionCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryFoveatedEventCfg(FactoryVariantEventCfg):
    grasp_fixation = EventTerm(
        func=GraspFixationContext,
        mode="startup",
        params={"force_threshold": 0.05, "confirmation_steps": 2},
    )


@configclass
class FactoryFoveatedTerminationsCfg(FactoryVariantTerminationsCfg):
    grasp_fixation = DoneTerm(func=update_grasp_fixation)


@configclass
class FactoryFoveatedEnvCfg(FactoryVariantEnvCfg):
    scene: FactoryFoveatedSceneCfg = FactoryFoveatedSceneCfg(num_envs=64)
    observations: FactoryFoveatedObservationsCfg = FactoryFoveatedObservationsCfg()
    events: FactoryFoveatedEventCfg = FactoryFoveatedEventCfg()
    terminations: FactoryFoveatedTerminationsCfg = FactoryFoveatedTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.terminations.progress_context.func = SymmetricVariantProgress
        self.num_rerenders_on_reset = 1
        # Place the board's center, accounting for its authored half-turn.
        board = self.scene.nistboard
        center_offset = Rotation.from_quat(board.init_state.rot).apply(NIST_BOARD_CFG.nist_board_center.pos)
        board.init_state.pos = tuple(np.asarray((0.65, 0.0, 0.0206)) - center_offset)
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
                source.func = _spawn_nist_colored_asset
                source.visual_material = PreviewSurfaceCfg(diffuse_color=color, roughness=0.8)
                source.visual_material_path = f"/World/NistColors/{name}"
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
class FactoryFoveatedOracleEnvCfg(FactoryFoveatedEnvCfg):
    """Execute learned robot and gaze actions for PPO or oracle-supervised DAgger."""

    def __post_init__(self) -> None:
        super().__post_init__()
        from isaaclab_tasks.contrib.nist.config.franka_factory_cfg import FrankaActionsCfg

        from .gaze import (
            LearnedGazeDinoTokens,
            NistGazeActionCfg,
            commanded_gaze_angles,
            grasp_gated_oracle_labels,
            motor_action_l2,
            motor_action_rate_l2,
            motor_last_action,
        )

        @configclass
        class OracleActionsCfg(FrankaActionsCfg):
            gaze = NistGazeActionCfg()

        @configclass
        class OracleObservationsCfg(ObsGroup):
            labels = ObsTerm(func=grasp_gated_oracle_labels)
            enable_corruption = False

        self.actions = OracleActionsCfg()
        self.observations.oracle = OracleObservationsCfg()
        self.observations.vision.tokens.func = LearnedGazeDinoTokens
        self.observations.proprio.gaze.func = commanded_gaze_angles
        self.observations.proprio.prev_action.func = motor_last_action
        self.observations.policy.prev_action.func = motor_last_action
        self.rewards.action_l2.func = motor_action_l2
        self.rewards.action_rate_l2.func = motor_action_rate_l2
