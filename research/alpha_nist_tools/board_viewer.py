# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inspect configured NIST boards and compare their fixture coverage in Viser, without simulation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab.sim.utils.newton_model_utils import resolve_display_color


def _display_rgb(linear):
    """Encode linear material colors for Viser, as Newton does for its shape colors."""
    color = np.clip(np.asarray(linear), 0.0, 1.0)
    return tuple(np.where(color <= 0.0031308, 12.92 * color, 1.055 * color ** (1.0 / 2.4) - 0.055))


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    color: tuple[float, float, float]
    path: str = ""


@cache
def read_meshes(path: str) -> tuple[tuple[Mesh, ...], tuple[str, ...]]:
    """Read visible geometry in the asset's rigid-body frame, retaining authored colors."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Asset not found: {path}. Set ISAACSIM_ASSET_ROOT or pass --asset-root.")
    stage = Usd.Stage.Open(path)
    if stage is None:
        raise ValueError(f"Cannot open USD asset: {path}")
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    body = next((p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)), stage.GetDefaultPrim())
    transforms = UsdGeom.XformCache()
    inverse = transforms.GetLocalToWorldTransform(body).GetInverse()
    meshes = []
    for prim in prims:
        if not prim.IsA(UsdGeom.Mesh) or "collision" in str(prim.GetPath()).lower():
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible or imageable.GetPurposeAttr().Get() == "guide":
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        faces, offset = [], 0
        for count in counts:
            polygon = indices[offset : offset + count]
            faces.extend((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, count - 1))
            offset += count
        matrix = np.asarray(transforms.GetLocalToWorldTransform(prim) * inverse)
        vertices = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
        color = resolve_display_color(stage, str(prim.GetPath())) or (0.65, 0.67, 0.7)
        if faces:
            meshes.append(
                Mesh(
                    vertices.astype(np.float32),
                    np.asarray(faces, dtype=np.uint32),
                    color,
                    str(prim.GetPath().MakeRelativePath(stage.GetDefaultPrim().GetPath())),
                )
            )
    if not meshes:
        raise ValueError(f"No visible mesh geometry in {path}")
    return tuple(meshes), tuple(layer.realPath for layer in stage.GetUsedLayers() if layer.realPath)


def family(name: str) -> str:
    return " ".join(name.split("_")[:2]) if "_" in name else "connectors"


class BoardCatalog:
    """Use registered task configurations and the assembly catalog as the placement/source owners."""

    def __init__(self):
        import gymnasium as gym

        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS

        self.variants = {v.name: v for v in ASSEMBLY_VARIANTS}
        self.tasks = tuple(
            task
            for task, spec in gym.registry.items()
            if task.startswith(("IsaacContrib-Factory-", "IsaacEye-AlphaNIST-"))
            and spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
        )
        self.stations = {}
        for variant in ASSEMBLY_VARIANTS:
            self.stations.setdefault(self.station_key(variant), variant)

    @staticmethod
    def station_key(variant):
        return Path(variant.fixed_asset.spawn.usd_path).name, tuple(np.round(variant.board_offset.pose, 5))

    @cache
    def configuration(self, task: str, assembly: str):
        from isaaclab_tasks.utils import resolve_task_config

        cfg, _ = resolve_task_config(task, None, overrides=[])
        if not hasattr(cfg.scene.fixed_asset.spawn, "assets_cfg"):
            cfg, _ = resolve_task_config(task, None, overrides=[f"presets={assembly}"])
        return cfg

    def attachment_map(self, task, assembly):
        from isaaclab_tasks.contrib.nist.assembly_keypoints import NIST_BOARD_CFG

        cfg = self.configuration(task, assembly)
        reset = cfg.events.reset_strategies
        reset = reset.params.get("reset_term", reset)
        board_reset = reset.params["terms"]["reset_board"]
        mapping = board_reset.params.get("asset_map")
        if mapping is None:
            return {"fixed_asset": self.variants[assembly].board_offset}
        return {key: getattr(NIST_BOARD_CFG, value) for key, value in mapping.items()}

    def attachment(self, task, assembly):
        return self.attachment_map(task, assembly)["fixed_asset"]

    def sources(self, task, assembly):
        scene = self.configuration(task, assembly).scene
        index = tuple(self.variants).index(assembly)
        sources = []
        for name in ("fixed_asset", "held_asset"):
            spawn = getattr(scene, name).spawn
            sources.append(spawn.assets_cfg[index] if hasattr(spawn, "assets_cfg") else spawn)
        return scene, *sources

    def board_spawn(self, task, assembly):
        spawn = self.configuration(task, assembly).scene.nistboard.spawn
        return spawn.assets_cfg[tuple(self.variants).index(assembly)] if hasattr(spawn, "assets_cfg") else spawn

    def inspect(self, task: str, assembly: str) -> dict:
        variant = self.variants[assembly]
        scene, fixed, held = self.sources(task, assembly)
        board_spawn = self.board_spawn(task, assembly)
        board_meshes, board_layers = read_meshes(board_spawn.usd_path)
        board_vertices = np.concatenate([m.vertices for m in board_meshes])
        bounds = np.array([board_vertices.min(0), board_vertices.max(0)])
        attachment = self.attachment(task, assembly)
        anchor = np.asarray(attachment.pos)
        fixed_vertices = np.concatenate([m.vertices for m in read_meshes(fixed.usd_path)[0]])
        fixed_vertices *= np.asarray(fixed.scale or (1.0, 1.0, 1.0))
        fixed_vertices = Rotation.from_quat(attachment.quat).apply(fixed_vertices) + anchor
        low, high = fixed_vertices.min(0), fixed_vertices.max(0)
        anchor_inside = bool(np.all(anchor[:2] >= bounds[0, :2] - 1e-4) and np.all(anchor[:2] <= bounds[1, :2] + 1e-4))
        overlaps = bool(np.all(high[:2] >= bounds[0, :2]) and np.all(low[:2] <= bounds[1, :2]))
        # Count separate fixture models, not apertures already cut into the plate mesh.
        represented = {Path(p).name for p in board_layers}
        if hasattr(board_spawn, "active_fixture"):
            from isaaclab_tasks.contrib.nist.board_fixtures import fixture_sources

            represented.update(Path(spawn.usd_path).name for _, spawn, _ in fixture_sources(board_spawn))
        for asset in vars(scene).values():
            spawn = getattr(asset, "spawn", None)
            if spawn is not None and hasattr(spawn, "usd_path"):
                represented.add(Path(spawn.usd_path).name)
        represented.add(Path(fixed.usd_path).name)
        missing = [v.name for key, v in self.stations.items() if key[0] not in represented]
        return dict(
            task=task,
            assembly=assembly,
            asset_class=family(assembly),
            board_source=board_spawn.usd_path,
            fixed_source=fixed.usd_path,
            held_source=held.usd_path,
            anchor_on_board=anchor_inside,
            reset_attachment_matches_catalog=bool(np.allclose(attachment.pose, variant.board_offset.pose, atol=1e-5)),
            fixture_overlaps_board=overlaps,
            board_bounds_m=bounds.tolist(),
            fixture_bounds_in_board_m=[low.tolist(), high.tolist()],
            fixture_stations_present=len(self.stations) - len(missing),
            fixture_stations_total=len(self.stations),
            absent_fixture_models=missing,
        )

    def audit(self, tasks):
        rows = [self.inspect(task, name) for task in tasks for name in self.variants]
        return dict(
            note="Nominal reset attachment geometry. Plate apertures are separate from socket/bolt/base models. "
            "The complete-board reference adds absent fixtures for inspection only; training scenes are unchanged.",
            tasks=len(tasks),
            assemblies=len(self.variants),
            fixture_stations=len(self.stations),
            placements_outside_board=[r for r in rows if not r["anchor_on_board"] or not r["fixture_overlaps_board"]],
            all_fixture_models_present=all(not r["absent_fixture_models"] for r in rows),
            cases=rows,
        )


class BoardViewer:
    """Keep the camera tuner's Viser interaction pattern, with queued task/asset selections."""

    def __init__(self, catalog, server, task):
        self.catalog, self.server = catalog, server
        self.commands = queue.Queue()
        self.handles = []
        self.center = np.zeros(3)
        gui = server.gui
        self.task = gui.add_dropdown("Task recipe", options=catalog.tasks, initial_value=task)
        self.asset_class = gui.add_dropdown(
            "Asset class", options=("all", *sorted({family(n) for n in catalog.variants}))
        )
        self.assembly = gui.add_dropdown("Assembly", options=tuple(catalog.variants))
        self.layout = gui.add_dropdown("Fixture layout", options=("As configured", "Complete-board reference"))
        self.show_held = gui.add_checkbox("Show held part at assembly", initial_value=False)
        self.labels = gui.add_checkbox("Station labels", initial_value=True)
        self.bench = gui.add_checkbox("Show bench", initial_value=False)
        self.status = gui.add_markdown("")
        home = gui.add_button("Frame board")
        home.on_click(lambda _: self.frame())

        @self.asset_class.on_update
        def filter_assemblies(_):
            self.assembly.options = tuple(n for n in catalog.variants if self.asset_class.value in ("all", family(n)))
            self.commands.put(True)

        for control in (self.task, self.assembly, self.layout, self.show_held, self.labels, self.bench):
            control.on_update(lambda _: self.commands.put(True))
        server.scene.set_up_direction("+z")

        @server.on_client_connect
        def connect(client):
            self.frame(client)

        self.render()
        server.initial_camera.position = self.center + (0.38, -0.46, 0.55)
        server.initial_camera.look_at = self.center
        server.initial_camera.up = (0.0, 0.0, 1.0)
        server.initial_camera.fov = 0.8
        server.initial_camera.near = 0.001

    def frame(self, client=None):
        for item in [client] if client else self.server.get_clients().values():
            item.camera.position = self.center + (0.38, -0.46, 0.55)
            item.camera.look_at = self.center
            item.camera.up_direction = (0.0, 0.0, 1.0)
            item.camera.fov = 0.8
            item.camera.near = 0.001

    def add_asset(self, prefix, spawn, position, quaternion):
        rotation = Rotation.from_quat(quaternion)
        wxyz = rotation.as_quat()[[3, 0, 1, 2]]
        from isaaclab.sim import CuboidCfg

        material = getattr(spawn, "visual_material", None)
        bindings = getattr(spawn, "visual_material_bindings", {})
        override = getattr(material, "diffuse_color", None)
        override = _display_rgb(override) if override is not None else None
        if isinstance(spawn, CuboidCfg):
            import trimesh

            box = trimesh.creation.box(extents=spawn.size)
            color = override or _display_rgb((0.4, 0.35, 0.3))
            meshes = (Mesh(box.vertices, box.faces, color),)
        else:
            meshes = read_meshes(spawn.usd_path)[0]
        for index, mesh in enumerate(meshes):
            binding = next(
                (
                    path
                    for part, path in bindings.items()
                    if not part or mesh.path == part or mesh.path.startswith(part + "/")
                ),
                None,
            )
            bound = self.material_colors.get(binding)
            color = override or (_display_rgb(bound) if bound is not None else mesh.color)
            self.handles.append(
                self.server.scene.add_mesh_simple(
                    f"/board/{prefix}/{index}",
                    mesh.vertices * np.asarray(getattr(spawn, "scale", None) or (1.0, 1.0, 1.0)),
                    mesh.faces,
                    position=position,
                    wxyz=wxyz,
                    color=tuple(np.clip(np.asarray(color) * 255, 0, 255).astype(np.uint8)),
                    side="double",
                )
            )

    def render(self):
        from isaaclab_tasks.contrib.nist.assembly_keypoints import NIST_BOARD_CFG
        from isaaclab_tasks.contrib.nist.assembly_profile import AssemblyProfile

        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        name = self.assembly.value
        variant = self.catalog.variants[name]
        scene, fixed, held = self.catalog.sources(self.task.value, name)
        board = scene.nistboard
        self.material_colors = {
            value.prim_path: value.spawn.diffuse_color
            for value in vars(scene).values()
            if getattr(getattr(value, "spawn", None), "diffuse_color", None) is not None
        }
        board_spawn = self.catalog.board_spawn(self.task.value, name)
        installed = {}
        if hasattr(board_spawn, "active_fixture"):
            from isaaclab_tasks.contrib.nist.board_fixtures import fixture_sources

            installed = {key: spawn for key, spawn, _ in fixture_sources(board_spawn)}
        position, rotation = np.asarray(board.init_state.pos), Rotation.from_quat(board.init_state.rot)
        self.center = position + rotation.apply(NIST_BOARD_CFG.nist_board_center.pos)
        self.add_asset("plate", board_spawn, position, rotation.as_quat())
        if self.bench.value:
            for key in ("table", "mount_board"):
                asset = getattr(scene, key, None)
                if asset is not None:
                    self.add_asset(key, asset.spawn, asset.init_state.pos, asset.init_state.rot)
        fixtures = (
            list(self.catalog.stations.values()) if self.layout.value == "Complete-board reference" else [variant]
        )
        if installed and self.layout.value == "As configured":
            fixtures = [v for v in self.catalog.stations.values() if v.name in installed]
            fixtures.append(variant)
        active_key = self.catalog.station_key(variant)
        for item in fixtures:
            station = self.catalog.stations[self.catalog.station_key(item)]
            selected = self.catalog.station_key(item) == active_key
            offset = self.catalog.attachment(self.task.value, name) if selected else item.board_offset
            root_p = position + rotation.apply(offset.pos)
            root_q = rotation * Rotation.from_quat(offset.quat)
            reference = item.fixed_asset.spawn
            bank = getattr(scene.fixed_asset.spawn, "assets_cfg", None)
            if bank is not None:
                reference = bank[tuple(self.catalog.variants).index(item.name)]
            spawn = fixed if selected else installed.get(item.name, reference)
            self.add_asset(station.name, spawn, root_p, root_q.as_quat())
            if self.labels.value:
                self.handles.append(
                    self.server.scene.add_label(
                        f"/board/labels/{station.name}", station.name, position=root_p + (0, 0, 0.045)
                    )
                )
        for key, offset in self.catalog.attachment_map(self.task.value, name).items():
            if key != "fixed_asset":
                asset = getattr(scene, key)
                self.add_asset(
                    key,
                    asset.spawn,
                    position + rotation.apply(offset.pos),
                    (rotation * Rotation.from_quat(offset.quat)).as_quat(),
                )
        if self.show_held.value:
            offset = self.catalog.attachment(self.task.value, name)
            fixed_p = position + rotation.apply(offset.pos)
            fixed_q = rotation * Rotation.from_quat(offset.quat)
            assembled = AssemblyProfile(variant.profile).assembled_offset
            align_q = Rotation.from_quat(variant.held_align.quat)
            held_q = fixed_q * Rotation.from_quat(assembled.quat) * align_q.inv()
            held_p = fixed_p + fixed_q.apply(assembled.pos) - held_q.apply(variant.held_align.pos)
            self.add_asset("held", held, held_p, held_q.as_quat())
        row = self.catalog.inspect(self.task.value, name)
        self.status.content = (
            f"**{name}**\n\nRecipe: `{self.task.value}`\n\n"
            f"Selected mounting anchor on board: **{row['anchor_on_board']}**\n\n"
            f"Configured fixture models: **{row['fixture_stations_present']}/"
            f"{row['fixture_stations_total']} stations**. "
            "Through-holes in the plate are separate from these fixture models.\n\n"
            f"Board: `{Path(row['board_source']).name}`\n\nFixed: `{Path(row['fixed_source']).name}`\n\n"
            f"Held: `{Path(row['held_source']).name}`\n\n"
            "Nominal attachment poses, before reset randomization. The complete-board reference adds "
            "inactive fixtures for comparison only. Training geometry is unchanged."
        )

    def tick(self):
        changed = False
        while not self.commands.empty():
            self.commands.get_nowait()
            changed = True
        if changed:
            try:
                with self.server.atomic():
                    self.render()
            except Exception as error:
                import logging

                logging.getLogger(__name__).exception("Board preview failed")
                self.status.content = f"Preview failed: {error}. Select another recipe or disable the last option."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--asset-root", type=Path, help="ISAACSIM_ASSET_ROOT containing the Isaac asset directory.")
    parser.add_argument("--task", default="IsaacContrib-Factory-Variant-Camera-Franka")
    parser.add_argument("--audit", type=Path, help="Write an audit of every assembly in every registered task recipe.")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.asset_root:
        os.environ["ISAACSIM_ASSET_ROOT"] = str(args.asset_root.resolve())
    catalog = BoardCatalog()
    if args.audit:
        report = catalog.audit(catalog.tasks)
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        args.audit.write_text(json.dumps(report, indent=2) + "\n")
        with args.audit.with_suffix(".csv").open("w") as stream:
            fields = (
                "task",
                "assembly",
                "asset_class",
                "anchor_on_board",
                "fixture_overlaps_board",
                "fixture_stations_present",
                "fixture_stations_total",
            )
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows({key: row[key] for key in fields} for row in report["cases"])
        print(
            f"BOARD_AUDIT {len(report['cases'])} cases; "
            f"{len(report['placements_outside_board'])} off-board; "
            f"complete fixtures={report['all_fixture_models_present']}",
            flush=True,
        )
    if args.audit_only:
        return
    import viser

    server = viser.ViserServer(host=args.host, port=args.port, label="AlphaNIST board inspection")
    viewer = BoardViewer(catalog, server, args.task)
    print(f"BOARD_VIEWER_READY http://{args.host}:{server.get_port()}", flush=True)
    try:
        while True:
            viewer.tick()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
