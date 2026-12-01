# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assembly pairs and their reset geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass

from isaaclab.assets import RigidObjectCfg

from . import factory_assets_cfg as assets
from .assembly_keypoints import NIST_BOARD_CFG, Offset
from .assembly_profile_cfg import AssemblyProfileCfg, DiscreteYawCfg, IncrementalSegmentCfg, UniformYawCfg
from .factory_presets import (
    GRASPED_POSE_RANGE,
    GRASPED_POSE_RANGE_CENTERED,
    FactoryAssemblyProfileCfg,
    FixedAssetTipCfg,
    HeldAssetAlignOffsetCfg,
    HeldAssetGraspDiameterCfg,
    HeldAssetGraspMiddleCfg,
    HeldAssetGraspPointCfg,
)
from .industreal_assets_cfg import industreal_asset_cfg


@dataclass(frozen=True, slots=True)
class AssemblyVariant:
    """One fixed/held asset pair and all geometry coupled to it."""

    name: str
    fixed_asset: RigidObjectCfg
    held_asset: RigidObjectCfg
    board_offset: Offset
    fixed_tip: Offset
    held_align: Offset
    held_grasp_point: Offset
    held_grasp_middle: Offset
    held_grasp_diameter: float
    profile: AssemblyProfileCfg
    grasped_pose_range: dict[str, tuple[float, float]]
    grasped_pose_range_centered: dict[str, tuple[float, float]]


_ASSET_PAIRS = (
    ("nut_thread_m4", assets.BOLT_M4_CFG, assets.NUT_M4_CFG, NIST_BOARD_CFG.bolt_m4),
    ("nut_thread_m8", assets.BOLT_M8_CFG, assets.NUT_M8_CFG, NIST_BOARD_CFG.bolt_m8),
    ("nut_thread_m12", assets.BOLT_M12_CFG, assets.NUT_M12_CFG, NIST_BOARD_CFG.bolt_m12),
    ("nut_thread_m16", assets.BOLT_M16_CFG, assets.NUT_M16_CFG, NIST_BOARD_CFG.bolt_m16),
    ("gear_mesh_small", assets.GEAR_BASE_CFG, assets.SMALL_GEAR_CFG, NIST_BOARD_CFG.gear_base),
    ("gear_mesh_medium", assets.GEAR_BASE_CFG, assets.MEDIUM_GEAR_CFG, NIST_BOARD_CFG.gear_base),
    ("gear_mesh_large", assets.GEAR_BASE_CFG, assets.LARGE_GEAR_CFG, NIST_BOARD_CFG.gear_base),
    ("rod_insert_4mm", assets.HOLE_4MM_CFG, assets.ROD_4MM_CFG, NIST_BOARD_CFG.hole_4mm),
    ("rod_insert_8mm", assets.HOLE_8MM_CFG, assets.ROD_8MM_CFG, NIST_BOARD_CFG.hole_8mm),
    ("rod_insert_12mm", assets.HOLE_12MM_CFG, assets.ROD_12MM_CFG, NIST_BOARD_CFG.hole_12mm),
    ("rod_insert_16mm", assets.HOLE_16MM_CFG, assets.ROD_16MM_CFG, NIST_BOARD_CFG.hole_16mm),
    (
        "peg_insert_4mm",
        assets.RECTANGULAR_HOLE_4MM_CFG,
        assets.RECTANGULAR_PEG_4MM_CFG,
        NIST_BOARD_CFG.rectangular_hole_4mm,
    ),
    (
        "peg_insert_8mm",
        assets.RECTANGULAR_HOLE_8MM_CFG,
        assets.RECTANGULAR_PEG_8MM_CFG,
        NIST_BOARD_CFG.rectangular_hole_8mm,
    ),
    (
        "peg_insert_12mm",
        assets.RECTANGULAR_HOLE_12MM_CFG,
        assets.RECTANGULAR_PEG_12MM_CFG,
        NIST_BOARD_CFG.rectangular_hole_12mm,
    ),
    (
        "peg_insert_16mm",
        assets.RECTANGULAR_HOLE_16MM_CFG,
        assets.RECTANGULAR_PEG_16MM_CFG,
        NIST_BOARD_CFG.rectangular_hole_16mm,
    ),
    ("usba", assets.USBA_SOCKET_CFG, assets.USBA_PLUG_CFG, NIST_BOARD_CFG.usba_socket),
    ("waterproof", assets.WATERPROOF_SOCKET_CFG, assets.WATERPROOF_PLUG_CFG, NIST_BOARD_CFG.waterproof_socket),
    ("bnc", assets.BNC_SOCKET_CFG, assets.BNC_PLUG_CFG, NIST_BOARD_CFG.bnc_socket),
    ("dsub", assets.DSUB_SOCKET_CFG, assets.DSUB_PLUG_CFG, NIST_BOARD_CFG.dsub_socket),
    ("rj45", assets.RJ45_SOCKET_CFG, assets.RJ45_PLUG_CFG, NIST_BOARD_CFG.rj45_socket),
)

_FIXED_TIPS = FixedAssetTipCfg()
_HELD_ALIGN_OFFSETS = HeldAssetAlignOffsetCfg()
_HELD_GRASP_POINTS = HeldAssetGraspPointCfg()
_HELD_GRASP_MIDDLES = HeldAssetGraspMiddleCfg()
_HELD_GRASP_DIAMETERS = HeldAssetGraspDiameterCfg()
_PROFILES = FactoryAssemblyProfileCfg()


def _make_variant(
    name: str, fixed_asset: RigidObjectCfg, held_asset: RigidObjectCfg, board_offset: Offset
) -> AssemblyVariant:
    return AssemblyVariant(
        name=name,
        fixed_asset=fixed_asset,
        held_asset=held_asset,
        board_offset=board_offset,
        fixed_tip=getattr(_FIXED_TIPS, name),
        held_align=getattr(_HELD_ALIGN_OFFSETS, name),
        held_grasp_point=getattr(_HELD_GRASP_POINTS, name),
        held_grasp_middle=getattr(_HELD_GRASP_MIDDLES, name),
        held_grasp_diameter=getattr(_HELD_GRASP_DIAMETERS, name),
        profile=getattr(_PROFILES, name),
        grasped_pose_range=getattr(GRASPED_POSE_RANGE, name),
        grasped_pose_range_centered=getattr(GRASPED_POSE_RANGE_CENTERED, name),
    )


DEFAULT_ASSEMBLY_VARIANTS = tuple(_make_variant(*pair) for pair in _ASSET_PAIRS)
"""The original 20 NIST pairs, selected when no variant override is supplied."""

DEFAULT_ASSEMBLY_VARIANT_NAMES = tuple(variant.name for variant in DEFAULT_ASSEMBLY_VARIANTS)
"""Default training and evaluation selection, in stable mesh-variant order."""


def _shift_grasp_range(
    pose_range: dict[str, tuple[float, float]], height_delta: float
) -> dict[str, tuple[float, float]]:
    """Move a grasp sampling range vertically by ``height_delta`` [m]."""
    return {**pose_range, "z": (pose_range["z"][0] + height_delta, pose_range["z"][1] + height_delta)}


def _industreal_peg_variant(size: int, *, rectangular: bool, diameter: float) -> AssemblyVariant:
    """Build an IndustReal peg and its deeper socket using measured USD dimensions [m]."""
    kind = "rectangular" if rectangular else "round"
    board_offset = getattr(NIST_BOARD_CFG, f"{'rectangular_hole' if rectangular else 'hole'}_{size}mm")
    name = f"industreal_{'peg' if rectangular else 'rod'}_insert_{size}mm"
    # The USD peg starts at z=0.003 m and the socket rim is z=0.028 m.
    # The donor task seats both USD roots together at full insertion.
    align = Offset(pos=(0.0, 0.0, 0.003))
    grasp = Offset(pos=(0.0, 0.0, 0.040))
    sampler = (
        DiscreteYawCfg(yaws=[0.0, math.pi / 2, math.pi, 3 * math.pi / 2])
        if rectangular and size == 4
        else DiscreteYawCfg(yaws=[0.0, math.pi])
        if rectangular
        else UniformYawCfg()
    )
    reference_name = f"{'peg' if rectangular else 'rod'}_insert_{size}mm"
    return AssemblyVariant(
        name=name,
        fixed_asset=industreal_asset_cfg(f"industreal_{kind}_hole_{size}mm", fixed=True, mass=0.1),
        held_asset=industreal_asset_cfg(f"industreal_{kind}_peg_{size}mm", fixed=False, mass=0.019),
        board_offset=board_offset,
        fixed_tip=Offset(pos=(0.0, 0.0, 0.028)),
        held_align=align,
        held_grasp_point=grasp,
        held_grasp_middle=grasp,
        held_grasp_diameter=diameter,
        profile=AssemblyProfileCfg(
            segments=[IncrementalSegmentCfg(start_sampler=sampler, start_pose=align, distance=(0.0, 0.0, 0.025))]
        ),
        grasped_pose_range=_shift_grasp_range(getattr(GRASPED_POSE_RANGE, reference_name), -0.014),
        grasped_pose_range_centered=_shift_grasp_range(getattr(GRASPED_POSE_RANGE_CENTERED, reference_name), -0.014),
    )


def _industreal_gear_variant(size: str, *, shaft_x: float, diameter: float, mass: float) -> AssemblyVariant:
    """Build an IndustReal gear pair with a shared base-root frame [m]."""
    align = Offset(pos=(shaft_x, 0.0, 0.005))
    grasp = Offset(pos=(shaft_x, 0.0, 0.017))
    tip = Offset(pos=(shaft_x, 0.0, 0.025))
    name = f"industreal_gear_mesh_{size}"
    reference_name = f"gear_mesh_{size}"
    return AssemblyVariant(
        name=name,
        fixed_asset=industreal_asset_cfg("industreal_gear_base", fixed=True, mass=0.1),
        held_asset=industreal_asset_cfg(f"industreal_gear_{size}", fixed=False, mass=mass),
        board_offset=NIST_BOARD_CFG.gear_base,
        fixed_tip=tip,
        held_align=align,
        held_grasp_point=grasp,
        held_grasp_middle=grasp,
        held_grasp_diameter=diameter,
        profile=AssemblyProfileCfg(
            segments=[
                IncrementalSegmentCfg(
                    fraction=(0.1, 1.0),
                    start_sampler=UniformYawCfg(),
                    start_pose=align,
                    distance=(0.0, 0.0, 0.020),
                )
            ]
        ),
        grasped_pose_range=_shift_grasp_range(getattr(GRASPED_POSE_RANGE, reference_name), -0.005),
        grasped_pose_range_centered=_shift_grasp_range(getattr(GRASPED_POSE_RANGE_CENTERED, reference_name), -0.005),
    )


INDUSTREAL_ASSEMBLY_VARIANTS = (
    *(
        _industreal_peg_variant(size, rectangular=False, diameter=diameter)
        for size, diameter in ((4, 0.003988), (8, 0.007986), (12, 0.011983), (16, 0.015983))
    ),
    *(
        _industreal_peg_variant(size, rectangular=True, diameter=diameter)
        for size, diameter in ((4, 0.003970), (8, 0.007964), (12, 0.011957), (16, 0.015957))
    ),
    _industreal_gear_variant("small", shaft_x=0.05075, diameter=0.0175, mass=0.019),
    _industreal_gear_variant("medium", shaft_x=0.02025, diameter=0.0295, mass=0.012),
    _industreal_gear_variant("large", shaft_x=-0.03025, diameter=0.0370, mass=0.019),
)
"""Opt-in IndustReal pairs, appended after the stable NIST catalog."""

INDUSTREAL_ASSEMBLY_VARIANT_NAMES = tuple(variant.name for variant in INDUSTREAL_ASSEMBLY_VARIANTS)
"""Names accepted by the variant selection event for IndustReal-only runs."""

# The reference reproduction selects only NIST pairs; external IndustReal USDs are unavailable.
ASSEMBLY_VARIANTS = DEFAULT_ASSEMBLY_VARIANTS
"""Ordered assembly variants. This order is also the Newton mesh-variant index."""

ASSEMBLY_VARIANT_NAMES = tuple(variant.name for variant in ASSEMBLY_VARIANTS)
"""Assembly names in mesh-variant index order."""
