# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive camera placement using live NIST geometry and the training renderer."""

from __future__ import annotations

import json
import math
import queue
from pathlib import Path

import newton
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab_tasks.contrib.nist.foveated.camera import (
    apply_mount_pose,
    look_at_opengl,
    opengl_to_viser,
    pose_document,
    viser_to_opengl,
)
from isaaclab_tasks.contrib.nist.foveated.observations import goal_position_w
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import assembly_variant_context

PREVIEW_RENDERERS = ("newton",)


class NistViserScene:
    """Show the native renderer's selected shapes at current physics poses."""

    def __init__(self, server, env):
        self.server, self.env = server, env
        self.backend = env.scene["eye"]._renderer.backend
        self.meshes = []

    def update(self, env_index):
        from .browser_replay import _shape_mesh

        model = self.backend.model
        sources = model._shape_current_sources()
        worlds, bodies = model.shape_world.numpy(), model.shape_body.numpy()
        flags = model.shape_flags.numpy()
        kinds, scales = model.shape_type.numpy(), model.shape_scale.numpy()
        local = model.shape_transform.numpy()
        colors = model.shape_color.numpy()
        poses = self.backend.state_0.body_q.numpy()
        origin = self.env.scene.env_origins[env_index].cpu().numpy()
        for handle in self.meshes:
            handle.remove()
        self.meshes.clear()
        for index in np.flatnonzero(
            ((worlds == env_index) | (worlds == -1)) & ((flags & int(newton.ShapeFlags.VISIBLE)) != 0)
        ):
            vertices, faces = _shape_mesh(model, index, int(kinds[index]), scales[index], sources=sources)
            rotation = Rotation.from_quat(local[index, 3:])
            position = local[index, :3].copy()
            if bodies[index] >= 0:
                body = poses[bodies[index]]
                body_rotation = Rotation.from_quat(body[3:])
                position = body[:3] + body_rotation.apply(position)
                rotation = body_rotation * rotation
            quaternion = rotation.as_quat()
            handle = self.server.scene.add_mesh_simple(
                f"/scene/shape_{index}",
                np.asarray(vertices, dtype=np.float32),
                np.asarray(faces, dtype=np.uint32).reshape(-1, 3),
                color=tuple(np.clip(colors[index] * 255, 0, 255).astype(np.uint8).tolist()),
                side="double",
                position=position - origin,
                wxyz=quaternion[[3, 0, 1, 2]],
            )
            self.meshes.append(handle)


def apply_native_foveation(eye, strength):
    """Update the native-grid sampling field while retaining captured ray buffers."""
    import warp as wp
    from isaaceye.sensors.foveated_rays import compute_explicit_ray_array
    from isaaceye.sensors.native_grid import grid_sample_indices, native_grid_directions
    from isaaceye.sensors.pooling import build_lowres_coords

    from isaaclab_tasks.contrib.nist.foveated.preview import foveation_cmf

    cmf = foveation_cmf(strength)
    if math.isclose(eye.cfg.cmf_a, cmf, rel_tol=1e-12):
        return
    if not eye._native_grid or eye._pooler is not None or eye.cfg.field_geometry != "spherical":
        raise ValueError("Interactive foveation requires an unpooled spherical native grid")
    eye.cfg.cmf_a = cmf
    coords, _ = build_lowres_coords(eye.cfg, device=str(eye.device))
    rays = native_grid_directions(
        coords,
        tangent_scale=1.0,
        image_rotation_deg=eye.cfg.image_rotation_deg,
        projection=eye.cfg.projection,
        camera_fov_rad=eye._camera_hfov_rad,
    )
    eye._sampling_coords = eye._ray_coords = coords
    eye._fixed_fov_ray_directions = rays
    eye._grid_indices = grid_sample_indices(coords)
    wp.copy(
        eye._foveated_rays, compute_explicit_ray_array(rays, device=str(eye.device)).reshape(eye._foveated_rays.shape)
    )
    eye._initialize_calibrated_gaze()


class CameraTuner:
    """Viser UI; callbacks enqueue commands and the simulation thread renders them."""

    def __init__(self, env, server, output: Path, initial_pose: dict | None = None, *, uniform=False):
        self.env, self.server, self.output = env, server, output
        self.uniform = uniform
        from .uniform_preview import PREVIEW_LENSES

        self.lenses = PREVIEW_LENSES
        self.commands = queue.SimpleQueue()
        self.default = pose_document(env.scene["eye"].cfg.offset.pos, env.scene["eye"].cfg.offset.rot)
        pose = initial_pose or self.default
        self.index = min(max(int(pose.get("environment", 0)), 0), env.num_envs - 1)
        self.lens = pose.get("preview_lens", "basler_wrist_pinhole" if uniform else "basler_fisheye")
        if self.lens not in self.lenses:
            raise ValueError(f"Unknown preview lens: {self.lens}")
        self.track_goal = False if uniform else bool(pose.get("preview_track_goal", True))
        self.renderer = "newton"
        # Saved poses from the original selector used "ovrtx" for minimal shading.
        if self.renderer == "ovrtx":
            self.renderer = "ovrtx_simple_diffuse_mdl"
        self.resolution = int(pose.get("preview_resolution", 128))
        self.foveation = 0.0 if uniform else float(pose.get("preview_foveation_strength", 1.0))
        from isaaclab_tasks.contrib.nist.foveated.preview import foveation_cmf

        foveation_cmf(self.foveation)
        if self.renderer not in PREVIEW_RENDERERS or self.resolution not in (128, 256):
            raise ValueError(f"Preview renderer must be one of {PREVIEW_RENDERERS} and resolution must be 128/256.")
        self.newton = None
        self.position = np.asarray(pose["position"])
        self.quaternion = np.asarray(pose["quaternion_xyzw"])
        self.generation = int(pose.get("generation", 0))
        self.revision = 0
        self.dirty = True
        self.scene_dirty = True
        self.scene = NistViserScene(server, env)
        server.scene.set_up_direction("+z")
        server.initial_camera.position = (1.9, 1.7, 1.3)
        server.initial_camera.look_at = (0.5, 0, 0.05)
        server.initial_camera.up = (0, 0, 1)
        server.scene.add_grid("/floor", width=3, height=3, plane="xy", position=(0.4, 0, -0.87))
        server.gui.configure_theme(control_layout="collapsible", control_width="large", show_share_button=False)
        server.gui.add_markdown(
            "# NIST camera placement\nDrag the camera gizmo or edit its full pose. Orbit the scene with the mouse."
        )
        self.status = server.gui.add_markdown("Preparing preview…")
        self.preview = server.gui.add_image(
            np.zeros((256, 256, 3), dtype=np.uint8),
            label="Live uniform scene view" if uniform else "Live foveated view",
            format="png",
        )
        self.lens_input = server.gui.add_dropdown(
            "Scene lens", tuple(self.lenses), initial_value=self.lens, visible=uniform
        )
        self.renderer_input = server.gui.add_dropdown("Renderer", PREVIEW_RENDERERS, initial_value=self.renderer)
        self.resolution_input = server.gui.add_dropdown(
            "Resolution", ("128", "256"), initial_value=str(self.resolution)
        )
        self.foveation_input = server.gui.add_slider(
            "Foveation strength", min=0.0, max=2.0, step=0.05, initial_value=self.foveation, visible=not uniform
        )
        server.gui.add_markdown(
            "**Uniform sensor raster**: compare the scene fisheye with the wrist's rectified pinhole lens. "
            "The preview uses the training camera directly, with a fixed viewing direction."
            if uniform
            else "Foveation: **0 = uniform**, **1 = current recipe**, **2 = stronger**. "
            "Keeps the fisheye lens, camera pose, field of view, and scene fixed."
        )
        server.gui.add_markdown(
            "`ovrtx_rgb` uses full RGB; `ovrtx_simple_diffuse_mdl` uses fast minimal shading. "
            "This selector changes the camera preview. The interactive scene uses Viser/WebGL."
        )
        with server.gui.add_folder("Camera mount"):
            self.position_input = server.gui.add_vector3("Position XYZ (m)", self.position, step=0.005)
            self.rotation_input = server.gui.add_vector3("Roll / pitch / yaw (deg)", self._euler(), step=1.0)
            self.track_input = server.gui.add_checkbox(
                "Follow assembly goal", initial_value=self.track_goal, visible=not uniform
            )
            server.gui.add_markdown(
                "Angles describe the physical camera (X right, Y down, Z forward). "
                + (
                    "The uniform scene camera stays fixed."
                    if uniform
                    else (
                        "Goal following rotates the retinal view inside this lens. "
                        "Turn it off to inspect the mount direction."
                    )
                )
            )
            aim = server.gui.add_button("Aim mount at goal")
            aim_target = server.gui.add_button("Aim mount at target object")
            server.gui.add_markdown(
                "Target object means the movable orange piece. Aiming at it turns off goal following."
            )
            use_view = server.gui.add_button("Use browser viewpoint as mount")
            restore = server.gui.add_button("Restore task camera")
        with server.gui.add_folder("Scene"):
            self.environment = server.gui.add_dropdown("Environment", self._options())
            resample = server.gui.add_button("New random scenes")
            overview = server.gui.add_button("Reset browser overview")
            server.gui.add_markdown(
                "The scene is paused while you tune. Each sample uses the task's table, "
                "robot configuration, and active assembly pair."
            )
        with server.gui.add_folder("Save camera", expand_by_default=False):
            save = server.gui.add_button("Save and download pose")
            self.export = server.gui.add_markdown("")
            self.saved = server.gui.add_markdown(f"Save location: `{output / 'camera_pose.json'}`")
        self.gizmo = server.scene.add_transform_controls(
            "/camera_mount",
            scale=0.18,
            depth_test=False,
            position=self.position,
            wxyz=opengl_to_viser(self.quaternion),
        )
        server.scene.add_frame("/camera_mount/axes", axes_length=0.12, axes_radius=0.003)
        self.goal = server.scene.add_icosphere("/goal", radius=0.008, color=(250, 80, 120))
        self.target = server.scene.add_icosphere("/target", radius=0.006, color=(250, 190, 60))
        self.optical = server.scene.add_frame("/retinal_camera", axes_length=0.09, axes_radius=0.002)
        self._add_lens_outline()

        async def numeric(event):
            if event.client_id is not None:
                cv = Rotation.from_euler("xyz", self.rotation_input.value, degrees=True).as_quat()
                self.commands.put(("pose", (self.position_input.value, viser_to_opengl(cv[[3, 0, 1, 2]]))))

        self.position_input.on_update(numeric)
        self.rotation_input.on_update(numeric)

        @self.lens_input.on_update
        async def lens(event):
            if event.client_id is not None:
                self.commands.put(("lens", event.target.value))

        @self.renderer_input.on_update
        async def renderer(event):
            if event.client_id is not None:
                self.commands.put(("renderer", event.target.value))

        @self.resolution_input.on_update
        async def resolution(event):
            if event.client_id is not None:
                self.commands.put(("resolution", int(event.target.value)))

        @self.foveation_input.on_update
        async def foveation(event):
            if event.client_id is not None:
                self.commands.put(("foveation", float(event.target.value)))

        @self.gizmo.on_update
        async def gizmo_update(event):
            self.commands.put(("pose", (np.array(event.target.position), viser_to_opengl(event.target.wxyz))))

        @self.track_input.on_update
        async def track(event):
            if event.client_id is not None:
                self.commands.put(("track", event.target.value))

        @self.environment.on_update
        async def environment(event):
            if event.client_id is not None:
                self.commands.put(("environment", int(event.target.value.split(":")[0])))

        @aim.on_click
        async def aim_mount(event):
            self.commands.put(("aim", None))

        @aim_target.on_click
        async def aim_at_target(event):
            self.commands.put(("aim_target", None))

        @restore.on_click
        async def restore_mount(event):
            self.commands.put(("pose", (self.default["position"], self.default["quaternion_xyzw"])))

        @resample.on_click
        async def random_scene(event):
            self.commands.put(("reset", None))

        @use_view.on_click
        async def from_view(event):
            if event.client is not None:
                self.commands.put(
                    ("pose", (np.array(event.client.camera.position), viser_to_opengl(event.client.camera.wxyz)))
                )

        @overview.on_click
        async def reset_view(event):
            if event.client is not None:
                event.client.camera.position = (1.9, 1.7, 1.3)
                event.client.camera.look_at = (0.5, 0, 0.05)
                event.client.camera.up_direction = (0, 0, 1)

        @save.on_click
        async def save_pose(event):
            self.commands.put(("save", event.client))

    def _euler(self):
        return Rotation.from_quat(opengl_to_viser(self.quaternion)[[1, 2, 3, 0]]).as_euler("xyz", degrees=True)

    def _options(self):
        context = assembly_variant_context(self.env)
        return [f"{i}: {context.variant_names[v]}" for i, v in enumerate(context.variant_ids.cpu().tolist())]

    def _add_lens_outline(self):
        camera = self.env.scene["eye"]._calibrated_camera if not self.uniform else self._uniform_eye().camera_model
        h, w = camera.image_size
        t = torch.linspace(0, 1, 64)
        pixels = torch.cat(
            (
                torch.stack((t * (w - 1), torch.zeros_like(t)), -1),
                torch.stack((torch.full_like(t, w - 1), t * (h - 1)), -1),
                torch.stack(((1 - t) * (w - 1), torch.full_like(t, h - 1)), -1),
                torch.stack((torch.zeros_like(t), (1 - t) * (h - 1)), -1),
            )
        )
        rays, valid = camera.unproject(pixels)
        rays = rays.numpy() * 0.25
        mask = valid.numpy() & np.roll(valid.numpy(), -1)
        boundary = np.stack((rays, np.roll(rays, -1, axis=0)), axis=1)[mask]
        self.server.scene.add_line_segments(
            "/camera_mount/lens", boundary.astype(np.float32), colors=(240, 180, 50), line_width=2
        )

    def _uniform_eye(self):
        from .uniform_preview import camera_name

        return self.env.scene[camera_name(self.lens, self.renderer, self.resolution)]

    def _goal_local(self):
        return (goal_position_w(self.env)[self.index] - self.env.scene.env_origins[self.index]).cpu().numpy()

    def _target_local(self):
        position = assembly_variant_context(self.env).apply("held_grasp_middle", self.env.scene["held_asset"])[0]
        return (position[self.index] - self.env.scene.env_origins[self.index]).cpu().numpy()

    def tick(self) -> None:
        """Apply queued UI commands and render at most one updated frame."""
        saves = []
        while not self.commands.empty():
            action, value = self.commands.get()
            if action == "pose":
                pose = pose_document(*value)
                self.position = np.asarray(pose["position"])
                self.quaternion = np.asarray(pose["quaternion_xyzw"])
            elif action == "lens":
                if value not in self.lenses:
                    raise ValueError(f"Unknown preview lens: {value}")
                self.lens = value
                self._add_lens_outline()
            elif action == "track":
                self.track_goal = False if self.uniform else bool(value)
            elif action == "renderer":
                self.renderer = value
            elif action == "resolution":
                self.resolution = value
            elif action == "foveation":
                self.foveation = value
            elif action == "environment":
                self.index = value
                self.scene_dirty = True
            elif action in ("aim", "aim_target"):
                try:
                    target = self._target_local() if action == "aim_target" else self._goal_local()
                    self.quaternion = look_at_opengl(self.position, target)
                    if action == "aim_target":
                        self.track_goal = False
                except ValueError as error:
                    self.status.content = str(error)
            elif action == "reset":
                self.env.reset()
                self.generation += 1
                self.scene_dirty = True
                self.environment.options = self._options()
                self.environment.value = self.environment.options[self.index]
            elif action == "save":
                saves.append(value)
            self.dirty = True
        if not self.dirty:
            return
        if self.uniform:
            eye = self._uniform_eye()
            positions = self.env.scene.env_origins + torch.tensor(
                self.position, device=self.env.device, dtype=torch.float32
            )
            orientations = torch.tensor(self.quaternion, device=self.env.device, dtype=torch.float32).expand(
                self.env.num_envs, -1
            )
            eye.set_world_poses(positions, orientations, convention="opengl")
            eye.update(0.0, force_recompute=True)
        else:
            camera_name = "eye_rgb" if self.renderer == "ovrtx_rgb" else "eye"
            if self.resolution == 256:
                camera_name += "_256"
            eye = self.env.scene[camera_name]
            apply_native_foveation(eye, self.foveation)
            apply_mount_pose(self.env, self.position, self.quaternion, self.track_goal, eye=eye, render=True)
        if self.scene_dirty:
            self.scene.update(self.index)
            self.scene_dirty = False
        frame = eye.data.output[eye.cfg.data_types[0]]
        frame = frame.torch if hasattr(frame, "torch") else frame
        image = frame[self.index, ..., :3].cpu().numpy().copy()
        self.revision += 1
        with self.server.atomic():
            scale = 256 // self.resolution
            self.preview.image = image.repeat(scale, axis=0).repeat(scale, axis=1)
            self.gizmo.position = self.position
            self.gizmo.wxyz = opengl_to_viser(self.quaternion)
            self.position_input.value = tuple(self.position)
            self.rotation_input.value = tuple(self._euler())
            self.track_input.value = self.track_goal
            self.lens_input.value = self.lens
            self.renderer_input.value = self.renderer
            self.resolution_input.value = str(self.resolution)
            self.foveation_input.value = self.foveation
            self.environment.value = self.environment.options[self.index]
            self.goal.position = self._goal_local()
            self.target.position = self._target_local()
            poses, rotations = (
                (eye.data.pos_w.torch, eye.data.quat_w_opengl.torch) if self.uniform else eye.get_world_poses()
            )
            self.optical.position = (poses[self.index] - self.env.scene.env_origins[self.index]).cpu().numpy()
            self.optical.wxyz = opengl_to_viser(rotations[self.index].cpu().numpy())
            mode = "Goal following" if self.track_goal else "Manual camera orientation"
            self.status.content = (
                f"**{self.environment.value}** · sample {self.generation} · preview {self.revision}  \n"
                f"{mode} · {self.renderer.upper()} · native {self.resolution} × {self.resolution} · "
                + (f"uniform · {self.lens}" if self.uniform else f"foveation {self.foveation:g}")
            )
            document = pose_document(self.position, self.quaternion)
            overrides = f"env.scene.eye.offset.pos={json.dumps(document['position'], separators=(',', ':'))} "
            overrides += f"env.scene.eye.offset.rot={json.dumps(document['quaternion_xyzw'], separators=(',', ':'))}"
            if self.uniform:
                overrides += " env.scene.eye.camera_calibration=" + json.dumps(
                    self.lenses[self.lens], separators=(",", ":")
                )
            else:
                overrides += f" env.scene.eye.cmf_a={eye.cfg.cmf_a:.10g}"
            self.export.content = f"Training overrides (OpenGL XYZW):\n```text\n{overrides}\n```"
        document.update(
            preview_track_goal=self.track_goal,
            preview_renderer=self.renderer,
            preview_resolution=self.resolution,
            preview_foveation_strength=self.foveation,
            environment=self.index,
            variant=self.environment.value.split(": ", 1)[1],
        )
        if self.uniform:
            document.update(
                preview_projection="uniform", preview_lens=self.lens, camera_calibration=self.lenses[self.lens]
            )
        # A small status artifact makes live preview/pose checks reproducible.
        self.output.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        Image.fromarray(image).save(self.output / "preview.png")
        status = {
            **document,
            "revision": self.revision,
            "generation": self.generation,
            "scene_meshes": len(self.scene.meshes),
        }
        status["retinal_quaternion_xyzw"] = rotations[self.index].cpu().tolist()
        status["goal_position"] = self._goal_local().tolist()
        status["target_position"] = self._target_local().tolist()
        (self.output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        for client in saves:
            content = (json.dumps(document, indent=2) + "\n").encode()
            path = self.output / "camera_pose.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
            if client is not None:
                client.send_file_download("camera_pose.json", content, save_immediately=True)
            self.saved.content = f"Saved to `{path}`"
        self.dirty = False
