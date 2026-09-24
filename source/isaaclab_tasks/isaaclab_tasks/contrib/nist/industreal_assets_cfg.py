# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Local IndustReal USDs for the reset-selectable Factory task."""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

from isaaclab_assets import ISAACLAB_ASSETS_DATA_DIR

from .factory_assets_cfg import (
    ASSEMBLY_CONTACT_MATERIAL_CFG,
    ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
    ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
    ASSEMBLY_SOCKET_COLLISION_PROPS_CFG,
    ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG,
)

INDUSTREAL_ASSET_DIR = Path(
    os.environ.get("ISAACLAB_INDUSTREAL_ASSET_DIR", f"{ISAACLAB_ASSETS_DATA_DIR}/Factory/industreal_ige")
)
"""Directory containing the 20 IndustReal USD files."""


def industreal_asset_cfg(name: str, *, fixed: bool, mass: float) -> RigidObjectCfg:
    """Configure one IndustReal assembly asset.

    Args:
        name: USD filename stem.
        fixed: Whether the asset is the kinematic socket or base.
        mass: Asset mass [kg].

    Returns:
        Rigid object configuration with local USD geometry.
    """
    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/{name.upper()}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(INDUSTREAL_ASSET_DIR / f"{name}.usd"),
            rigid_props=ASSEMBLY_SOCKET_RIGID_BODY_PROPS_CFG if fixed else ASSEMBLY_PLUG_RIGID_BODY_PROPS_CFG,
            activate_contact_sensors=True,
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            collision_props=ASSEMBLY_SOCKET_COLLISION_PROPS_CFG if fixed else ASSEMBLY_PLUG_COLLISION_PROPS_CFG,
            physics_material=ASSEMBLY_CONTACT_MATERIAL_CFG,
            make_uninstanceable=True,
        ),
    )
