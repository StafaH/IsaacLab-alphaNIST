# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Copy IndustReal USDs with mesh-level collisions required by Newton variants."""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Usd, UsdPhysics


def prepare_asset(source: Path, destination: Path) -> None:
    """Move an instanceable Xform collider's API to its enclosed mesh.

    Args:
        source: Original USD path.
        destination: Prepared USD path.
    """
    stage = Usd.Stage.Open(str(source))
    if stage is None:
        raise ValueError(f"Could not open {source}")
    colliders = [
        prim for prim in stage.TraverseAll() if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetTypeName() == "Xform"
    ]
    if len(colliders) != 1:
        raise ValueError(f"Expected one Xform collider in {source}, found {len(colliders)}")
    collider = colliders[0]
    collider.SetInstanceable(False)
    meshes = [prim for prim in Usd.PrimRange(collider) if prim.GetTypeName() == "Mesh"]
    if len(meshes) != 1:
        raise ValueError(f"Expected one collider mesh in {source}, found {len(meshes)}")
    mesh = meshes[0]
    UsdPhysics.CollisionAPI.Apply(mesh)
    UsdPhysics.MeshCollisionAPI.Apply(mesh).GetApproximationAttr().Set("sdf")
    collider.RemoveAPI(UsdPhysics.CollisionAPI)
    collider.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(destination))


def main() -> None:
    """Prepare the complete 20-file IndustReal set for local training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("destination_dir", type=Path)
    args = parser.parse_args()
    names = (
        *(
            f"industreal_{kind}_{part}_{size}mm.usd"
            for kind in ("round", "rectangular")
            for part in ("hole", "peg")
            for size in (4, 8, 12, 16)
        ),
        "industreal_gear_base.usd",
        *(f"industreal_gear_{size}.usd" for size in ("small", "medium", "large")),
    )
    missing = [name for name in names if not (args.source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing IndustReal USDs: {', '.join(missing)}")
    for name in names:
        prepare_asset(args.source_dir / name, args.destination_dir / name)
    print(f"Prepared {len(names)} assets in {args.destination_dir}")


if __name__ == "__main__":
    main()
