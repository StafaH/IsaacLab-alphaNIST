# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD composition contract for a full board with a separately simulated active target."""

from types import SimpleNamespace

import numpy as np

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab.assets import RigidObjectCfg
from isaaclab.sim import UsdFileCfg, use_stage

import isaaclab_tasks.contrib.nist.assembly_variants as catalog
from isaaclab_tasks.contrib.nist.board_fixtures import board_with_fixtures
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset


def test_compound_board_keeps_inactive_collisions_without_duplicate_targets(tmp_path, monkeypatch):
    """Fixture aliases share one station; inactive shapes move with the sole board rigid body."""

    def source(name):
        path = tmp_path / f"{name}.usda"
        stage = Usd.Stage.CreateNew(str(path))
        root = UsdGeom.Xform.Define(stage, "/Asset")
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        body = UsdGeom.Xform.Define(stage, "/Asset/Body").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.05)
        shape = UsdGeom.Cube.Define(stage, "/Asset/Body/Shape")
        shape.CreateSizeAttr(0.01)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        material = UsdShade.Material.Define(stage, "/Asset/Looks/Finish")
        shader = UsdShade.Shader.Define(stage, "/Asset/Looks/Finish/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.2, 0.5, 0.9))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
        stage.GetRootLayer().Save()
        return RigidObjectCfg(prim_path="/Unused", spawn=UsdFileCfg(usd_path=str(path)))

    board, first, second = [source(name) for name in ("board", "socket", "gear_base")]
    variants = (
        SimpleNamespace(name="socket", fixed_asset=first, board_offset=Offset(pos=(0.1, 0.0, 0.0))),
        SimpleNamespace(name="gear_small", fixed_asset=second, board_offset=Offset(pos=(0.2, 0.0, 0.0))),
        SimpleNamespace(name="gear_large", fixed_asset=second, board_offset=Offset(pos=(0.2, 0.0, 0.0))),
    )
    monkeypatch.setattr(catalog, "ASSEMBLY_VARIANTS", variants)
    stage = Usd.Stage.CreateInMemory()
    with use_stage(stage):
        for name in ("Board",):
            UsdShade.Material.Define(stage, f"/Looks/{name}")
        for active, excluded, included, expected_x in (
            (first, "socket", "gear_small", 0.2),
            (second, "gear_small", "socket", 0.1),
        ):
            spawn = board_with_fixtures(board, active).spawn.replace(
                visual_material_bindings={"": "/Looks/Board"},
            )
            root_path = f"/Board_{excluded}"
            root = spawn.func(root_path, spawn)
            fixtures = stage.GetPrimAtPath(f"{root_path}/Body/Fixtures")
            assert [prim.GetName() for prim in fixtures.GetChildren()] == [included]
            bodies = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
            assert [str(prim.GetPath()) for prim in bodies] == [f"{root_path}/Body"]
            fixture = fixtures.GetChildren()[0]
            assert not any(prim.HasAPI(UsdPhysics.MassAPI) for prim in Usd.PrimRange(fixture))
            assert any(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in Usd.PrimRange(fixture))
            fixture_shape = stage.GetPrimAtPath(f"{fixture.GetPath()}/Body/Shape")
            material, _ = UsdShade.MaterialBindingAPI(fixture_shape).ComputeBoundMaterial()
            assert str(material.GetPath()) == f"{fixture.GetPath()}/Looks/Finish"
            board_shape = stage.GetPrimAtPath(f"{root_path}/Body/Shape")
            material, _ = UsdShade.MaterialBindingAPI(board_shape).ComputeBoundMaterial()
            assert str(material.GetPath()) == "/Looks/Board"
            UsdGeom.Xformable(bodies[0]).AddTranslateOp().Set(Gf.Vec3d(0.4, 0.5, 0.6))
            transform = UsdGeom.Xformable(fixture).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            np.testing.assert_allclose(transform.Transform(Gf.Vec3d(0)), (expected_x + 0.4, 0.5, 0.6))
