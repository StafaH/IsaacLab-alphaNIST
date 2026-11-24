# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inactive receptacles welded to a measured taskboard, excluding its separately simulated target."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass


def fixture_sources(cfg):
    """Yield each distinct inactive fixture once, using the task's resolved contact/material settings."""
    from .assembly_variants import ASSEMBLY_VARIANTS

    seen = set()
    for variant in ASSEMBLY_VARIANTS:
        source = Path(variant.fixed_asset.spawn.usd_path).name
        if source in seen:
            continue
        seen.add(source)
        if variant.name == cfg.active_fixture:
            continue
        bindings = cfg.fixture_material_bindings.get(variant.name, {})
        spawn = variant.fixed_asset.spawn.replace(
            collision_props=cfg.fixture_collision_props,
            physics_material=cfg.fixture_physics_material,
            rigid_props=None,
            mass_props=None,
            articulation_props=None,
            activate_contact_sensors=False,
            make_uninstanceable=True,
            visual_material=None,
            visual_material_bindings=bindings,
        )
        yield variant.name, spawn, variant.board_offset


@sim_utils.clone
def spawn_board_with_fixtures(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Compose fixture references as shapes of the board, preserving a single rigid body."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    board = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    # Keep the board override on its existing geometry. A strong binding on the
    # parent would otherwise recolor the fixtures added below, hiding their finishes.
    binding = UsdShade.MaterialBindingAPI(board).GetDirectBindingRel()
    if binding and binding.GetTargets():
        for prim in Usd.PrimRange(board):
            if prim.IsA(UsdGeom.Gprim):
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if material:
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                    )
        board.RemoveProperty(binding.GetName())
    body = next(prim for prim in Usd.PrimRange(board) if prim.HasAPI(UsdPhysics.RigidBodyAPI))
    for name, source, offset in fixture_sources(cfg):
        root = source.func(f"{body.GetPath()}/Fixtures/{name}", source, translation=offset.pos, orientation=offset.quat)
        for prim in list(Usd.PrimRange(root)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            if prim.HasAPI(UsdPhysics.MassAPI):
                prim.RemoveAPI(UsdPhysics.MassAPI)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.IsA(UsdPhysics.Joint):
                prim.SetActive(False)
    return board


@configclass
class BoardWithFixturesCfg(sim_utils.UsdFileCfg):
    """Measured board plus fixtures other than the task's separately simulated target."""

    func: Callable = spawn_board_with_fixtures
    active_fixture: str = ""
    fixture_collision_props: sim_utils.CollisionPropertiesCfg | None = None
    fixture_physics_material: sim_utils.RigidBodyMaterialCfg | None = None
    fixture_material_bindings: dict[str, dict[str, str]] = {}


def board_with_fixtures(board: RigidObjectCfg, active_fixed: RigidObjectCfg) -> RigidObjectCfg:
    """Add every inactive mating fixture without duplicating the selected target's collision geometry."""
    from .assembly_variants import ASSEMBLY_VARIANTS

    active_source = Path(active_fixed.spawn.usd_path).name
    active = next(v for v in ASSEMBLY_VARIANTS if Path(v.fixed_asset.spawn.usd_path).name == active_source)
    values = {field.name: copy.deepcopy(getattr(board.spawn, field.name)) for field in fields(sim_utils.UsdFileCfg)}
    values.pop("func")
    return board.replace(
        spawn=BoardWithFixturesCfg(
            **values,
            active_fixture=active.name,
            fixture_collision_props=copy.deepcopy(active_fixed.spawn.collision_props),
            fixture_physics_material=copy.deepcopy(active_fixed.spawn.physics_material),
        )
    )
