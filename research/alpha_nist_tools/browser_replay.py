# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Portable scene motion and retinal projection for standalone browser replay.

No simulator, model checkpoint, or image sequence is needed to view an export.
The scene geometry is shared; episodes contain body/camera poses and lens masks.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).with_name("browser_replay_assets")


def pack_arrays(arrays: dict[str, np.ndarray], metadata: dict) -> bytes:
    """Encode lossless little-endian arrays with a versioned JSON directory."""
    chunks, directory, offset = [], {}, 0
    for name, value in arrays.items():
        value = np.asarray(value)
        if value.dtype.kind not in "fiu" or value.dtype.itemsize not in (1, 4):
            raise ValueError(f"Unsupported replay dtype: {value.dtype}")
        value = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        padding = (-offset) % 4
        chunks.append(bytes(padding))
        offset += padding
        directory[name] = {"offset": offset, "shape": list(value.shape), "dtype": value.dtype.str}
        data = value.tobytes()
        chunks.append(data)
        offset += len(data)
    header = json.dumps({"version": 1, "arrays": directory, "metadata": metadata}, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 4)
    return struct.pack("<I", len(header)) + header + b"".join(chunks)


def write_packet(path: Path, arrays: dict[str, np.ndarray], metadata: dict, key: str) -> int:
    """Write a compressed script payload, also loadable directly with file://."""
    payload = pack_arrays(arrays, metadata)
    encoded = base64.b64encode(gzip.compress(payload, compresslevel=9, mtime=0)).decode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"window.REPLAY_DATA ??= {{}}; window.REPLAY_DATA[{json.dumps(key)}] = '{encoded}';\n")
    return len(payload)


def write_viewer(output: Path, manifest: dict) -> None:
    """Install the offline viewer and episode directory alongside shared assets."""
    for name in ("app.js", "index.html", "THIRD_PARTY_LICENSES.txt"):
        shutil.copy2(ASSETS / name, output / name)
    (output / "manifest.js").write_text("window.REPLAY_MANIFEST = " + json.dumps(manifest, default=str) + ";\n")


def _shape_mesh(model, index, kind, scale, sources=None):
    import newton

    if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
        mesh = (model.shape_source if sources is None else sources)[index]
        return np.asarray(mesh.vertices) * scale, np.asarray(mesh.indices)
    factories = {
        newton.GeoType.BOX: lambda: newton.Mesh.create_box(*scale, duplicate_vertices=True, compute_inertia=False),
        newton.GeoType.SPHERE: lambda: newton.Mesh.create_sphere(scale[0], compute_inertia=False),
        newton.GeoType.CAPSULE: lambda: newton.Mesh.create_capsule(
            *scale[:2], up_axis=newton.Axis.Z, compute_inertia=False
        ),
        newton.GeoType.CYLINDER: lambda: newton.Mesh.create_cylinder(
            *scale[:2], up_axis=newton.Axis.Z, barrel_radius=scale[2], compute_inertia=False
        ),
        newton.GeoType.CONE: lambda: newton.Mesh.create_cone(*scale[:2], up_axis=newton.Axis.Z, compute_inertia=False),
        newton.GeoType.ELLIPSOID: lambda: newton.Mesh.create_ellipsoid(*scale, compute_inertia=False),
        newton.GeoType.PLANE: lambda: newton.Mesh.create_plane(
            *np.where(scale[:2] > 0, scale[:2], 10), compute_inertia=False
        ),
    }
    if kind not in factories:
        raise ValueError(f"Unsupported browser geometry {kind}")
    mesh = factories[kind]()
    return np.asarray(mesh.vertices), np.asarray(mesh.indices)


class BrowserRecorder:
    """Record NIST visual bodies and executed camera poses before episode reset.

    Positions [m] are environment-local, rotations are XYZW quaternions, and
    camera axes are OpenGL (+X right, +Y up, -Z forward). Frames remain discrete.
    """

    def __init__(self, env, cases, output, checkpoint_iteration, camera_names=("eye",)):
        self.env, self.cases = env, cases
        self.output = Path(output) / "browser"
        self.output.mkdir(parents=True)
        self.eye = env.scene["eye"]
        self.renderer = self.eye._renderer
        if not hasattr(self.renderer, "backend"):
            raise ValueError("Capture requires the native NIST Newton renderer")
        self.step, self.active = 0, [True] * len(cases)
        self.frames = [[] for _ in cases]
        self.origins = env.scene.env_origins.cpu().numpy()
        self.views = []
        self.arrays = {}
        for index, name in enumerate(camera_names):
            camera = env.scene[name]
            foveated = hasattr(camera.cfg, "foveated_res")
            if foveated:
                if camera._pooler is not None or not camera._native_grid:
                    raise ValueError("Browser replay requires unpooled native-grid perception")
                width = height = camera.cfg.foveated_res
                order = camera._grid_indices.cpu().numpy()
            else:
                width, height = camera.cfg.width, camera.cfg.height
                order = np.arange(width * height)
            suffix = "" if index == 0 else "_" + name
            view = dict(
                name=name,
                label="Scene" if name == "eye" else "Wrist",
                projection="foveated" if foveated else "uniform",
                width=width,
                height=height,
                directions="directions" + suffix,
                camera="camera" + suffix,
                mask="mask" + suffix,
            )
            self.views.append(view)
            # Preserve the actual renderer rays, including calibration and image orientation.
            ray_bundle = camera._render_data.camera_rays.numpy().reshape(-1, 2, 3)
            if np.any(ray_bundle[:, 0]):
                raise ValueError("A fixed optical center is required")
            self.arrays[view["directions"]] = ray_bundle[order, 1].astype(np.float32)
        self.width, self.height = self.views[0]["width"], self.views[0]["height"]
        self.manifest = {
            "version": 1,
            "title": "Alpha NIST · PPO episode replay",
            "checkpoint_iteration": checkpoint_iteration,
            "step_dt": env.step_dt,
            "width": self.width,
            "height": self.height,
            "cases": [],
            "camera": self.eye.cfg.to_dict(),
            "views": self.views,
            "rendering": "WebGL rasterization + recorded retinal lookup",
            "pose_convention": "environment-local metres, quaternion XYZW, OpenGL camera axes",
            "overview": {"position": [1.05, -0.65, 0.65], "target": [0.55, 0, 0.12]},
        }
        self.body_ids = []
        self._export_geometry()
        write_packet(self.output / "scene.js", self.arrays, {"cases": self.manifest["cases"]}, "scene")
        self.reference_dir = Path(output) / "references"
        self.reference_dir.mkdir()

    def _export_geometry(self):
        from newton import ShapeFlags

        model = self.renderer.backend.model
        sources = model._shape_current_sources()
        visible = model.shape_flags.numpy() & int(ShapeFlags.VISIBLE)
        worlds = model.shape_world.numpy()
        bodies = model.shape_body.numpy()
        local_poses = model.shape_transform.numpy()
        colors = model.shape_color.numpy()
        kinds = model.shape_type.numpy()
        scales = model.shape_scale.numpy()
        mesh_cache, mesh_ids = {}, {}
        for env_index, case in enumerate(self.cases):
            selected = [int(i) for i in np.flatnonzero((worlds == env_index) | (worlds == -1)) if visible[i]]
            body_ids = sorted({int(bodies[i]) for i in selected if bodies[i] >= 0})
            self.body_ids.append(body_ids)
            body_map = {body: i for i, body in enumerate(body_ids)}
            shapes = []
            for index in selected:
                # Hash once per source/scale; mesh payloads are shared across reset states.
                source_key = (id(sources[index]), int(kinds[index]), tuple(scales[index]))
                if source_key not in mesh_cache:
                    vertices, indices = _shape_mesh(model, index, int(kinds[index]), scales[index], sources=sources)
                    vertices, indices = vertices.astype(np.float32), indices.astype(np.uint32).reshape(-1)
                    digest = hashlib.sha256(vertices.tobytes() + indices.tobytes()).hexdigest()
                    if digest not in mesh_ids:
                        mesh_id = len(mesh_ids)
                        mesh_ids[digest] = mesh_id
                        self.arrays[f"v{mesh_id}"] = vertices
                        self.arrays[f"i{mesh_id}"] = indices
                    mesh_cache[source_key] = mesh_ids[digest]
                shapes.append(
                    {
                        "geometry": mesh_cache[source_key],
                        "body": body_map.get(int(bodies[index]), -1),
                        "pose": (
                            local_poses[index] - np.r_[self.origins[env_index], np.zeros(4)]
                            if bodies[index] < 0
                            else local_poses[index]
                        ).tolist(),
                        "color": colors[index].tolist(),
                    }
                )
            self.manifest["cases"].append(
                {
                    "id": case["id"],
                    "variant": case["variant"],
                    "reset": case["reset"],
                    "trial": case.get("trial", 0),
                    "body_count": len(body_ids),
                    "shapes": shapes,
                }
            )

    def capture(self, indices, terminal=False):
        if not indices:
            return
        captured_views = []
        for view in self.views:
            sensor = self.env.scene[view["name"]]
            if terminal:
                sensor.update(0.0, force_recompute=True)
            rgb = sensor.data.output["rgb"]  # synchronizes geometry and executed camera transform
            rgb = rgb.torch if hasattr(rgb, "torch") else rgb
            cameras = sensor._render_data.camera_transforms.numpy().reshape(-1, 7)
            if view["projection"] == "foveated":
                valid = sensor.calibrated_fov_sample_mask() & sensor._sampling_coords.valid_mask
                masks = valid[:, sensor._grid_indices].cpu().numpy()
            else:
                masks = np.broadcast_to(
                    (~sensor._invalid_pixels).cpu().numpy().reshape(1, -1),
                    (len(self.origins), view["width"] * view["height"]),
                )
            captured_views.append((view, cameras, masks, rgb))
        bodies = self.renderer.backend.state_0.body_q.numpy()
        from PIL import Image

        for index in indices:
            pose = bodies[self.body_ids[index]].copy()
            pose[:, :3] -= self.origins[index]
            if not np.isfinite(pose).all():
                raise ValueError(f"Invalid replay poses: {self.cases[index]['id']} step {self.step}")
            frame_views = {}
            for view, cameras, masks, rgb in captured_views:
                camera = cameras[index].copy()
                camera[:3] -= self.origins[index]
                if not np.isfinite(camera).all():
                    raise ValueError(f"Invalid replay poses: {self.cases[index]['id']} step {self.step}")
                frame_views[view["camera"]] = camera
                frame_views[view["mask"]] = np.packbits(masks[index], bitorder="little")
                if self.step == 0 or terminal or self.step % 50 == 0:
                    suffix = "" if view["name"] == "eye" else "-" + view["name"]
                    Image.fromarray(rgb[index, ..., :3].cpu().numpy()).save(
                        self.reference_dir / f"{self.cases[index]['id']}{suffix}-{self.step:04d}.png"
                    )
            frame = (self.step, pose, frame_views)
            # The horizon capture may revisit the final step; never duplicate simulation time.
            if self.frames[index] and self.frames[index][-1][0] == self.step:
                self.frames[index][-1] = frame
            else:
                self.frames[index].append(frame)

    def close(self):
        if not self.frames:
            return
        total_raw = 0
        for index, case in enumerate(self.cases):
            frames = self.frames[index]
            if not frames:
                continue
            steps, bodies, frame_views = zip(*frames)
            arrays = {
                "steps": np.array(steps, dtype=np.uint32),
                "bodies": np.stack(bodies),
                **{key: np.stack([view[key] for view in frame_views]) for key in frame_views[0]},
            }
            metadata = {key: value for key, value in case.items() if key != "trace"}
            total_raw += write_packet(self.output / "episodes" / f"{case['id']}.js", arrays, metadata, case["id"])
            self.manifest["cases"][index].update(
                frames=len(frames),
                outcome=case.get("outcome", "incomplete"),
                duration_s=float(steps[-1] * self.env.step_dt),
            )
            case["replay_frames"] = len(frames)
            self.manifest["cases"][index].update(
                first_training_termination=case.get("first_training_termination"),
                capture_end_reason=case.get("capture_end_reason"),
                scores=case.get("scores"),
            )
        # Geometry descriptors live in scene.js only, so later captures can share that file.
        manifest = {
            **self.manifest,
            "cases": [{k: v for k, v in c.items() if k != "shapes"} for c in self.manifest["cases"]],
        }
        write_viewer(self.output, manifest)
        sizes = {str(p.relative_to(self.output)): p.stat().st_size for p in self.output.rglob("*") if p.is_file()}
        (self.output.parent / "storage.json").write_text(
            json.dumps(
                {
                    "files": sizes,
                    "episode_bytes": sum(n for p, n in sizes.items() if p.startswith("episodes/")),
                    "total_bytes": sum(sizes.values()),
                    "episode_uncompressed_bytes": total_raw,
                    "frames": sum(len(f) for f in self.frames),
                    "shared_geometry_count": (len(self.arrays) - len(self.views)) // 2,
                },
                indent=2,
            )
        )
        self.frames = []
