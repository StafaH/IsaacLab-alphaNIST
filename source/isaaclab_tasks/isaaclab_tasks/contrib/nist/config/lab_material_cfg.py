# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Calibrated taskboard finishes, declared through standard Preview Surface materials."""

from isaaclab.sim import PreviewSurfaceCfg

BOARD_SURFACE = PreviewSurfaceCfg(
    diffuse_color=(0.62, 0.62, 0.59), roughness=0.34, brightness_variation=0.06, roughness_variation=0.025
)
SOCKET_SURFACE = PreviewSurfaceCfg(
    diffuse_color=(0.78, 0.75, 0.68), roughness=0.41, brightness_variation=0.06, roughness_variation=0.025
)
STEEL_SURFACE = PreviewSurfaceCfg(
    diffuse_color=(0.56, 0.58, 0.60),
    roughness=0.27,
    metallic=0.90,
    brightness_variation=0.06,
    roughness_variation=0.025,
)
DARK_STEEL_SURFACE = PreviewSurfaceCfg(
    diffuse_color=(0.25, 0.25, 0.24),
    roughness=0.30,
    metallic=0.85,
    brightness_variation=0.06,
    roughness_variation=0.025,
)

# One explicit finish per fixed-asset variant; missing catalog entries fail at composition.
FIXED_ASSET_MATERIALS = {
    "nut_thread_m4": DARK_STEEL_SURFACE,
    "nut_thread_m8": DARK_STEEL_SURFACE,
    "nut_thread_m12": DARK_STEEL_SURFACE,
    "nut_thread_m16": DARK_STEEL_SURFACE,
    "gear_mesh_small": STEEL_SURFACE,
    "gear_mesh_medium": STEEL_SURFACE,
    "gear_mesh_large": STEEL_SURFACE,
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
    "dsub": SOCKET_SURFACE,
    "rj45": SOCKET_SURFACE,
}
