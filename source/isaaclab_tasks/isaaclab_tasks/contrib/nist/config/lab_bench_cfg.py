# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Physical bench geometry for the calibrated AlphaNIST scene."""

from pathlib import Path

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sim import (
    CollisionPropertiesCfg,
    CuboidCfg,
    MultiAssetSpawnerCfg,
    PreviewSurfaceCfg,
    RigidBodyPropertiesCfg,
    UsdFileCfg,
)

from ..factory_assets_cfg import GROUND_CFG, NIST_BOARD_TOP_HEIGHT

_INCH = 0.0254
_TABLE_DEPTH = 30 * _INCH
_TABLE_WIDTH = 60 * _INCH
_TABLE_HEIGHT = 29 * _INCH
_MOUNT_WIDTH = 36 * _INCH
_MOUNT_THICKNESS = 0.5 * _INCH
_MOUNT_SETBACK = 9.5 * _INCH

# The Franka faces +X. The base is laterally centered on the mounting board,
# with its root on the board's top face at z=0. The board reaches behind the
# tabletop to support the robot. Rear-edge locations are estimated from photos.
_TABLE_REAR_X = 0.095
_MOUNT_REAR_X = -0.18
_TABLE_FRONT_X = _TABLE_REAR_X + _TABLE_DEPTH
_CAMERA_SIDE_Y = -_MOUNT_WIDTH / 2 - _MOUNT_SETBACK
_TABLE_TOP_Z = -_MOUNT_THICKNESS


def _support(prim_path, size, position, color):
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=CuboidCfg(
            size=size,
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=CollisionPropertiesCfg(),
            visual_material=PreviewSurfaceCfg(diffuse_color=color, roughness=0.8),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


# Only the top thickness is estimated. The 29-inch dimension is floor to
# tabletop, and the black mounting board sits directly above that surface.
_TABLETOP_THICKNESS = 0.038
LAB_TABLE_CFG = _support(
    "{ENV_REGEX_NS}/Table",
    (_TABLE_DEPTH, _TABLE_WIDTH, _TABLETOP_THICKNESS),
    (
        _TABLE_REAR_X + _TABLE_DEPTH / 2,
        _CAMERA_SIDE_Y + _TABLE_WIDTH / 2,
        _TABLE_TOP_Z - _TABLETOP_THICKNESS / 2,
    ),
    (0.53, 0.39, 0.24),
)
LAB_MOUNT_BOARD_CFG = _support(
    "{ENV_REGEX_NS}/MountBoard",
    (_TABLE_FRONT_X - _MOUNT_REAR_X, _MOUNT_WIDTH, _MOUNT_THICKNESS),
    ((_TABLE_FRONT_X + _MOUNT_REAR_X) / 2, 0.0, -_MOUNT_THICKNESS / 2),
    (0.045, 0.047, 0.050),
)
# The NIST taskboard is centered on the black mat.
LAB_TASKBOARD_CENTER = (*LAB_MOUNT_BOARD_CFG.init_state.pos[:2], NIST_BOARD_TOP_HEIGHT)

LAB_GROUND_CFG = GROUND_CFG.replace(
    init_state=GROUND_CFG.init_state.replace(pos=(0.0, 0.0, _TABLE_TOP_Z - _TABLE_HEIGHT))
)


LAB_LIGHTING_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/LabLighting",
    cloning_contexts=("isaaclab.cloner:UsdReplicateContext",),
    spawn=MultiAssetSpawnerCfg(
        assets_cfg=[
            UsdFileCfg(
                usd_path=str(Path(__file__).parents[1] / "assets/realistic_lab/lab_lighting.usda"),
                variants={"panorama": panorama, "floor": "panorama"},
            )
            for panorama in ("lab_reference", "lab_shades", "lab_adjacent", "lab_similar")
        ],
    ),
)
