# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Camera-free compact Franka assembly task shared by teacher and visual recipes."""

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.utils.configclass import configclass

from ..assembly_keypoints import NIST_BOARD_CFG
from ..factory_variant_env_cfg import FactoryVariantEnvCfg, FactoryVariantEventCfg, FactoryVariantTerminationsCfg
from ..factory_variant_scene_cfg import FactoryVariantSceneCfg
from ..mdp.grasp import GraspFixationContext, update_grasp_fixation
from ..mdp.terminations import SymmetricVariantProgress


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
