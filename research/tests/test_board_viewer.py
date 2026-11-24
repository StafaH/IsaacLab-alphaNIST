# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry contracts for the simulator-free board inspector."""

import numpy as np
from alpha_nist_tools.board_viewer import read_meshes

from pxr import Gf, Usd, UsdGeom, UsdPhysics


def test_usd_geometry_is_in_body_frame_and_excludes_hidden_colliders(tmp_path):
    """An asset root pose must not be applied twice when its meshes attach to the board."""
    path = tmp_path / "part.usda"
    stage = Usd.Stage.CreateNew(str(path))
    body = UsdGeom.Xform.Define(stage, "/Part")
    stage.SetDefaultPrim(body.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    body.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    for name in ("visible", "hidden", "collisions/shape"):
        mesh = UsdGeom.Mesh.Define(stage, f"/Part/{name}")
        mesh.CreatePointsAttr([(0, 0, 0), (0.1, 0, 0), (0.1, 0.1, 0), (0, 0.1, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateDisplayColorAttr([(0.2, 0.4, 0.6)])
        UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(0.4, 0, 0))
        if name == "hidden":
            mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    stage.GetRootLayer().Save()

    meshes, _ = read_meshes(str(path))

    assert len(meshes) == 1
    np.testing.assert_allclose(meshes[0].vertices, [(0.4, 0, 0), (0.5, 0, 0), (0.5, 0.1, 0), (0.4, 0.1, 0)], atol=1e-7)
    np.testing.assert_array_equal(meshes[0].faces, [(0, 1, 2), (0, 2, 3)])
    np.testing.assert_allclose(meshes[0].color, (0.4845292, 0.6651851, 0.7977377), atol=1e-7)

    # The inspector must show the same configured material override as the training renderer.
    from types import SimpleNamespace

    from alpha_nist_tools.board_viewer import BoardViewer

    from isaaclab.sim import PreviewSurfaceCfg, UsdFileCfg

    captured = []
    scene = SimpleNamespace(add_mesh_simple=lambda *args, **kwargs: captured.append(kwargs))
    viewer = SimpleNamespace(server=SimpleNamespace(scene=scene), handles=[], material_colors={})
    for material in (None, PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.1))):
        spawn = UsdFileCfg(usd_path=str(path), visual_material=material)
        BoardViewer.add_asset(viewer, "part", spawn, (0, 0, 0), (0, 0, 0, 1))
    viewer.material_colors = {"/Looks/Calibrated": (0.1, 0.1, 0.1)}
    for target in ("visible", "another_component"):
        spawn = UsdFileCfg(usd_path=str(path), visual_material_bindings={target: "/Looks/Calibrated"})
        BoardViewer.add_asset(viewer, "part", spawn, (0, 0, 0), (0, 0, 0, 1))
    assert [tuple(mesh["color"]) for mesh in captured] == [(123, 169, 203), (89, 89, 89), (89, 89, 89), (123, 169, 203)]


def test_bench_preview_accepts_procedural_cuboids():
    """The measured mounting board is a CuboidCfg, without USD-specific path or scale fields."""
    from types import SimpleNamespace

    from alpha_nist_tools.board_viewer import BoardViewer

    from isaaclab.sim import CuboidCfg

    captured = []
    scene = SimpleNamespace(add_mesh_simple=lambda *args, **kwargs: captured.append((args, kwargs)))
    viewer = SimpleNamespace(server=SimpleNamespace(scene=scene), handles=[], material_colors={})
    BoardViewer.add_asset(viewer, "mount", CuboidCfg(size=(0.9, 0.7, 0.01)), (0, 0, 0), (0, 0, 0, 1))
    vertices = captured[0][0][1]
    np.testing.assert_allclose(vertices.max(0) - vertices.min(0), (0.9, 0.7, 0.01))
    assert captured[0][1]["position"] == (0, 0, 0)


def test_shared_gear_base_keeps_its_viewer_identity_when_the_selected_gear_changes():
    """Assembly selection must not replace the shared station's scene node or move its base."""
    from pathlib import Path
    from types import SimpleNamespace

    from alpha_nist_tools.board_viewer import BoardCatalog, BoardViewer

    catalog = BoardCatalog()
    bases = []
    for layout in ("As configured", "Complete-board reference"):
        for assembly in ("gear_mesh_small", "gear_mesh_medium", "gear_mesh_large"):
            captured = []
            viewer = SimpleNamespace(
                catalog=catalog,
                task=SimpleNamespace(value="IsaacContrib-Factory-Variant-Camera-Franka"),
                assembly=SimpleNamespace(value=assembly),
                layout=SimpleNamespace(value=layout),
                show_held=SimpleNamespace(value=True),
                labels=SimpleNamespace(value=False),
                bench=SimpleNamespace(value=False),
                handles=[],
                status=SimpleNamespace(content=""),
                add_asset=lambda name, spawn, pos, quat: captured.append(
                    (name, spawn.usd_path, tuple(pos), tuple(quat))
                ),
            )
            BoardViewer.render(viewer)
            base = [item for item in captured if Path(item[1]).name == "gear_base.usd"]
            assert len(base) == 1
            bases.append(base[0])
            selected = [item for item in captured if item[0] == "held"]
            assert Path(selected[0][1]).stem == f"gear_{assembly.removeprefix('gear_mesh_')}"
    assert all(base == bases[0] for base in bases)
