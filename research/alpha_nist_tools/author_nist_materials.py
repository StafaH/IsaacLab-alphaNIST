# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build portable NIST assets with baked finishes; geometry and physics remain unchanged."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ASSETS = Path(__file__).resolve().parents[2] / "source/isaaclab_tasks/isaaclab_tasks/contrib/nist/assets/NIST"

# Match the parts by station in PR #24's top-down comparison. The upstream
# Factory role colors do not encode these per-part appearances.
REFERENCE_FINISHES = {
    "nut_m4": "BlackSteel",
    "nut_m8": "BlackSteel",
    "rectangular_peg_4mm": "BlackSteel",
    "rectangular_peg_8mm": "BlackSteel",
    "rectangular_peg_12mm": "BlackSteel",
    "usb_a_plug": "BlackPlastic",
    "usb_a_socket": "BlackPlastic",
    "rj45_socket": "BluePlastic",
    "rj45_plug": "Socket",
    "waterproof_plug": "Socket",
}


def geometry_digest(stage):
    """Hash meshes in the rigid-body frame, independent of USD namespace spelling."""
    transforms = UsdGeom.XformCache()
    body = next(prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI))
    inverse = transforms.GetLocalToWorldTransform(body).GetInverse()
    records = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            matrix = np.asarray(transforms.GetLocalToWorldTransform(prim) * inverse)
            local = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
            local = np.round(local, 9)
            local[local == 0] = 0.0
            digest = hashlib.sha256(local.tobytes())
            for value in (mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()):
                digest.update(np.asarray(value).tobytes())
            digest.update(str(prim.HasAPI(UsdPhysics.CollisionAPI)).encode())
            records.append(digest.hexdigest())
    return hashlib.sha256("".join(sorted(records)).encode()).hexdigest()


def body_properties(stage):
    """Record authored body/mass/contact properties independently of their prim path."""
    body = next(prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI))
    return {
        prop.GetName(): str(prop.Get())
        for prop in body.GetAttributes()
        if prop.HasAuthoredValueOpinion()
        and prop.GetName().startswith(("physics:", "physxRigidBody:", "physxContactReport:"))
    }


def normalize_body_root(stage):
    """Give every part one stable body path, preserving its body frame and world geometry."""
    root = stage.GetDefaultPrim()
    bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(bodies) != 1:
        raise ValueError(f"Expected one rigid body in {stage.GetRootLayer().identifier}")
    body = bodies[0]
    if body == root:
        return False
    transforms = UsdGeom.XformCache()
    root_world = transforms.GetLocalToWorldTransform(root)
    body_world = transforms.GetLocalToWorldTransform(body)
    schemas = [name for name in body.GetAppliedSchemas() if "Body" in name or "Mass" in name or "ContactReport" in name]
    layer = stage.GetRootLayer()
    registry = Usd.SchemaRegistry()
    for name in schemas:
        definition = registry.FindAppliedAPIPrimDefinition(name)
        for prop_name in definition.GetPropertyNames() if definition else ():
            if layer.GetPropertyAtPath(body.GetPath().AppendProperty(prop_name)):
                Sdf.CopySpec(
                    layer, body.GetPath().AppendProperty(prop_name), layer, root.GetPath().AppendProperty(prop_name)
                )
                body.RemoveProperty(prop_name)
        root.AddAppliedSchema(name)
        body.RemoveAppliedSchema(name)
    children = [prim.GetPath() for prim in root.GetChildren()]
    content = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("Content"))
    content.AddTransformOp().Set(root_world * body_world.GetInverse())
    for path in children:
        editor = Usd.NamespaceEditor(stage)
        editor.MovePrimAtPath(path, content.GetPath().AppendChild(path.name))
        if not editor.CanApplyEdits():
            raise ValueError(f"Cannot normalize body namespace {path}")
        editor.ApplyEdits()
    UsdGeom.Xformable(root).MakeMatrixXform().Set(body_world)
    return True


def author_asset(source: Path, destination: Path, finish: str):
    """Replace legacy Factory MDL role colors; retain the real2sim Preview Surface components."""
    original = Usd.Stage.Open(str(source))
    before = geometry_digest(original)
    physics = body_properties(original)
    if destination.exists():
        destination.unlink()
    layer = Sdf.Layer.CreateNew(str(destination), args={"format": "usdc"})
    layer.TransferContent(original.Flatten())
    stage = Usd.Stage.Open(layer)
    replacements = []
    preserved_dark = []
    materials = [prim for prim in stage.Traverse() if prim.IsA(UsdShade.Material)]
    for prim in materials:
        material = UsdShade.Material(prim)
        output = material.GetSurfaceOutput("mdl")
        if not output or not output.HasConnectedSource():
            continue
        if prim.IsInstanceProxy():
            raise ValueError(f"Cannot edit instanced material {prim.GetPath()}")
        source_shader, _, _ = material.ComputeSurfaceSource("mdl")
        color = source_shader.GetInput("diffuse_color_constant").Get()
        dark = color is not None and max(color) <= 0.05
        roughness = source_shader.GetInput("reflection_roughness").Get()
        metallic = source_shader.GetInput("metallic_constant").Get()
        # Remove the obsolete shader/output definitions from this owned flattened layer.
        # No geometry or binding targets are changed. The referenced finish is authored once.
        for child in list(prim.GetChildren()):
            stage.RemovePrim(child.GetPath())
        for prop in list(prim.GetProperties()):
            if prop.GetName().startswith("outputs:"):
                prim.RemoveProperty(prop.GetName())
        if dark:
            # Authored black connector details are component materials, not Factory role colors.
            shader = UsdShade.Shader.Define(stage, prim.GetPath().AppendChild("Shader"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness if roughness is not None else 0.5)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic if metallic is not None else 0.0)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            preserved_dark.append(str(prim.GetPath()))
        else:
            prim.GetReferences().SetReferences([Sdf.Reference("./materials.usda", f"/NistMaterials/{finish}")])
            replacements.append(str(prim.GetPath()))
    assert replacements, f"No legacy material surfaces in {source}"
    normalized = normalize_body_root(stage)
    if normalized:
        root = str(stage.GetDefaultPrim().GetPath())
        replacements = [root + "/Content" + path[len(root) :] for path in replacements]
        preserved_dark = [root + "/Content" + path[len(root) :] for path in preserved_dark]
    assert geometry_digest(stage) == before, f"Geometry changed while authoring {source}"
    assert body_properties(stage) == physics, f"Body properties changed while authoring {source}"
    layer.Save()
    result = Usd.Stage.Open(str(destination))
    assert geometry_digest(result) == before
    assert result.GetDefaultPrim()
    # Asset-scoped references must also compose correctly beneath another parent.
    parent = Usd.Stage.CreateInMemory()
    parent.DefinePrim("/Review").GetReferences().AddReference(str(destination))
    assert parent.GetPrimAtPath("/Review")
    return {
        "geometry_sha256": before,
        "finish": finish,
        "materials": replacements,
        "preserved_dark_materials": preserved_dark,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "body_root_normalized": normalized,
    }


def main():
    from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory-root", type=Path, required=True, help="Factory/NIST directory from the asset cache")
    parser.add_argument("--output", type=Path, required=True, help="Isolated authoring directory")
    parser.add_argument("--library", type=Path, default=ASSETS / "calibrated/materials.usda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.library.resolve() != (args.output / "materials.usda").resolve():
        shutil.copy2(args.library, args.output / "materials.usda")
    records = {}
    for variant in ASSEMBLY_VARIANTS:
        for role, asset in (("fixed", variant.fixed_asset), ("held", variant.held_asset)):
            filename = Path(asset.spawn.usd_path).stem
            if filename in records:
                continue
            if filename.startswith("dsub"):
                source = ASSETS / f"{filename}.usda"
            else:
                source = args.factory_root / f"{filename}.usd"
            finish = (
                "Steel"
                if role == "held" or variant.name.startswith(("gear_", "rod_", "peg_"))
                else ("DarkSteel" if variant.name.startswith("nut_thread_") else "Socket")
            )
            finish = REFERENCE_FINISHES.get(filename, finish)
            records[filename] = author_asset(source, args.output / f"{filename}.usd", finish)
            records[filename]["source"] = (
                f"repository:source/isaaclab_tasks/isaaclab_tasks/contrib/nist/assets/NIST/{filename}.usda"
                if filename.startswith("dsub")
                else f"https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Factory/NIST/{filename}.usd"
            )
    (args.output / "manifest.json").write_text(json.dumps({"assets": records}, indent=2) + "\n")
    print(f"Authored {len(records)} portable assets in {args.output}")


if __name__ == "__main__":
    main()
