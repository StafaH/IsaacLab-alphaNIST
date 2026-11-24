# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Calibrated taskboard finishes, declared through standard Preview Surface materials."""

from isaaclab.sim import PreviewSurfaceCfg

BOARD_SURFACE = PreviewSurfaceCfg(diffuse_color=(0.86, 0.85, 0.81), roughness=0.34)
PLASTIC_SURFACE = PreviewSurfaceCfg(diffuse_color=(0.86, 0.85, 0.81), roughness=0.42)
SOCKET_SURFACE = PreviewSurfaceCfg(diffuse_color=(0.78, 0.75, 0.68), roughness=0.41)
STEEL_SURFACE = PreviewSurfaceCfg(diffuse_color=(0.56, 0.58, 0.60), roughness=0.27, metallic=0.90)
DARK_STEEL_SURFACE = PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.24), roughness=0.30, metallic=0.85)

# One explicit finish per fixed-asset variant; missing catalog entries fail at composition.
FIXED_ASSET_MATERIALS = {
    "nut_thread_m4": DARK_STEEL_SURFACE,
    "nut_thread_m8": DARK_STEEL_SURFACE,
    "nut_thread_m12": DARK_STEEL_SURFACE,
    "nut_thread_m16": DARK_STEEL_SURFACE,
    "gear_mesh_small": PLASTIC_SURFACE,
    "gear_mesh_medium": PLASTIC_SURFACE,
    "gear_mesh_large": PLASTIC_SURFACE,
    "rod_insert_4mm": STEEL_SURFACE,
    "rod_insert_8mm": STEEL_SURFACE,
    "rod_insert_12mm": STEEL_SURFACE,
    "rod_insert_16mm": STEEL_SURFACE,
    "peg_insert_4mm": STEEL_SURFACE,
    "peg_insert_8mm": STEEL_SURFACE,
    "peg_insert_12mm": STEEL_SURFACE,
    "peg_insert_16mm": STEEL_SURFACE,
    "usba": SOCKET_SURFACE,
    "waterproof": SOCKET_SURFACE,
    "bnc": SOCKET_SURFACE,
    "dsub": STEEL_SURFACE,
    "rj45": SOCKET_SURFACE,
}


def asset_material_bindings(name: str, material_path: str, *, held: bool = False) -> dict[str, str]:
    """Calibrate metal meshes without overriding the measured D-sub housing and blue riser."""
    if name != "dsub":
        return {"": material_path}
    if held:
        parent = "connector/d_sub_male"
        meshes = ("mesh99_0205", "mesh99_0204", "mesh99_0203", "mesh99_0202", "mesh99_0201")
    else:
        parent = "connector/d_sub_female_connector"
        meshes = ("mesh793", "mesh792", "mesh791")
    return {f"{parent}/{mesh}": material_path for mesh in meshes}
