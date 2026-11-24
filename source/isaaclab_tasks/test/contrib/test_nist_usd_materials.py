# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Published NIST USD assets own their rigid frames and approved surface finishes."""

import json
from pathlib import Path

import pytest

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS

pytestmark = pytest.mark.kitless


def test_authored_parts_are_portable_and_preserve_calibrated_finishes():
    expected = {"Steel": (0.9, 0.27), "DarkSteel": (0.85, 0.30), "Socket": (0.0, 0.41)}
    paths = {
        Path(asset.spawn.usd_path)
        for variant in ASSEMBLY_VARIANTS
        for asset in (variant.fixed_asset, variant.held_asset)
    }
    directory = next(iter(paths)).parent
    manifest = json.loads((directory / "manifest.json").read_text())["assets"]
    assert len(paths) == len(manifest)
    for path in paths:
        stage = Usd.Stage.Open(str(path))
        root = stage.GetDefaultPrim()
        assert root and root.HasAPI(UsdPhysics.RigidBodyAPI), path
        bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        assert bodies == [root], path
        assert all(Path(layer.realPath).parent == directory for layer in stage.GetUsedLayers() if layer.realPath)
        finish = manifest[path.stem]["finish"]
        for material_path in manifest[path.stem]["materials"]:
            material = UsdShade.Material(stage.GetPrimAtPath(material_path))
            assert material and not material.GetSurfaceOutput("mdl"), (path, material_path)
            shader, _, _ = material.ComputeSurfaceSource()
            assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
            assert shader.GetInput("metallic").Get() == pytest.approx(expected[finish][0])
            assert shader.GetInput("roughness").Get() == pytest.approx(expected[finish][1])
            color = shader.GetInput("diffuseColor").Get()
            assert color[2] >= min(color[0], color[1]) * 0.9, (path, color)
        parent = Usd.Stage.CreateInMemory()
        parent.DefinePrim("/Part").GetReferences().AddReference(str(path))
        assert parent.GetPrimAtPath("/Part").HasAPI(UsdPhysics.RigidBodyAPI)
        assert any(prim.IsA(UsdGeom.Mesh) for prim in parent.Traverse())


def test_dsub_retains_upstream_component_materials_including_black_mdl():
    from isaaclab_tasks.contrib.nist.factory_assets_cfg import NIST_ASSET_DIR

    for name in ("dsub_socket_real2sim", "dsub_plug_real2sim"):
        original = Usd.Stage.Open(str(NIST_ASSET_DIR.parent / f"{name}.usda"))
        authored = Usd.Stage.Open(str(NIST_ASSET_DIR / f"{name}.usd"))
        retained = []
        for prim in original.Traverse():
            if not prim.IsA(UsdShade.Material):
                continue
            material = UsdShade.Material(prim)
            shader, _, _ = material.ComputeSurfaceSource()
            if not shader:
                shader, _, _ = material.ComputeSurfaceSource("mdl")
                if not shader:
                    continue
                color = shader.GetInput("diffuse_color_constant").Get()
                if color is None or max(color) > 0.05:
                    continue
                expected = {"diffuseColor": color}
            else:
                expected = {key: shader.GetInput(key).Get() for key in ("diffuseColor", "roughness", "metallic")}
            # Normalization nests original children beneath Content without changing materials.
            old = str(prim.GetPath())
            prefix = str(original.GetDefaultPrim().GetPath())
            candidates = (old, prefix + "/Content" + old[len(prefix) :])
            replacement = next(
                UsdShade.Material(authored.GetPrimAtPath(p)) for p in candidates if authored.GetPrimAtPath(p)
            )
            target, _, _ = replacement.ComputeSurfaceSource()
            for key, value in expected.items():
                assert target.GetInput(key).Get() == value, (name, old, key)
            retained.append(old)
        assert retained
