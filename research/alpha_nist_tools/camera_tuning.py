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
from PIL import Image
from scipy.spatial.transform import Rotation

from isaaclab_tasks.contrib.nist.mdp.assembly_variants import assembly_variant_context
from isaaclab_tasks.contrib.nist.mdp.vision import goal_position_w
from isaaclab_tasks.contrib.nist.utils.camera import (
    apply_mount_pose,
    look_at_opengl,
    opengl_to_viser,
    pose_document,
    viser_to_opengl,
)

from .foveated_preview import FoveatedPreview
from .uniform_preview import (
    D415_PREVIEW_LENSES,
    D415_PREVIEW_RESOLUTIONS,
    PREVIEW_LENSES,
    PREVIEW_RESOLUTIONS,
    camera_name,
    d415_camera_name,
)

PREVIEW_RENDERERS = ("newton",)

# Estimated from the lab photos using the board and table edges for scale and
# the D415 housing for yaw. The mount is expressed in Franka-base coordinates.
_D415_LAB_POSITION = (0.65, -0.71, 0.43)
_D415_LAB_AIM = (0.39, 0.03, 0.045)

_D415_RESET_RANGES = {
    "translation_min_m": (-0.02, -0.02, -0.02),
    "translation_max_m": (0.02, 0.02, 0.02),
    "rotation_min_deg": (-5.0, -5.0, -5.0),
    "rotation_max_deg": (5.0, 5.0, 5.0),
}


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

    from isaaclab_tasks.contrib.nist.utils.camera import foveation_cmf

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

    def __init__(
        self,
        env,
        server,
        output: Path,
        initial_pose: dict | None = None,
        *,
        uniform=False,
        scene_v2=False,
        scene_sampler=None,
    ):
        self.env, self.server, self.output = env, server, output
        self.uniform = uniform
        self.scene_v2 = scene_v2
        self.lenses = D415_PREVIEW_LENSES if scene_v2 else PREVIEW_LENSES
        self.resolutions = D415_PREVIEW_RESOLUTIONS if scene_v2 else PREVIEW_RESOLUTIONS
        self.commands = queue.SimpleQueue()
        self.default = pose_document(env.scene["eye"].cfg.offset.pos, env.scene["eye"].cfg.offset.rot)
        pose = initial_pose or self.default
        self.index = min(max(int(pose.get("environment", 0)), 0), env.num_envs - 1)
        default_lens = next(iter(self.lenses)) if scene_v2 or not uniform else "basler_wrist_pinhole"
        self.lens = pose.get("preview_lens", default_lens)
        if self.lens not in self.lenses:
            raise ValueError(f"Unknown preview lens: {self.lens}")
        self.stream = pose.get("preview_stream", "rgb") if scene_v2 else "rgb"
        if self.stream not in ("rgb", "depth"):
            raise ValueError(f"Unknown preview stream: {self.stream}")
        self.track_goal = False if uniform else bool(pose.get("preview_track_goal", True))
        self.renderer = "newton"
        self.resolution = pose.get("preview_resolution", "hd" if scene_v2 else 128)
        if isinstance(self.resolution, str) and self.resolution.isdecimal():
            self.resolution = int(self.resolution)
        self.foveation = 0.0 if uniform else float(pose.get("preview_foveation_strength", 1.0))
        from isaaclab_tasks.contrib.nist.utils.camera import foveation_cmf

        foveation_cmf(self.foveation)
        if self.resolution not in self.resolutions:
            choices = ", ".join(self.resolutions.values())
            raise ValueError(f"Unsupported preview resolution {self.resolution}. Choose from {choices}.")
        self.position = np.asarray(pose["position"])
        self.quaternion = np.asarray(pose["quaternion_xyzw"])
        self.generation = int(pose.get("generation", 0))
        self.revision = 0
        self.dirty = True
        self.scene_dirty = True
        self.sampled_mount_offsets = None
        self.camera_reset_ranges = pose.get("initial_camera_ranges", _D415_RESET_RANGES)
        self.scene_sampler = scene_sampler
        self.scene_sampled = bool(pose.get("initial_scene_sampled", False))
        if scene_v2 and pose.get("initial_camera_sampled", False):
            self.sampled_mount_offsets = self._sample_mount_offsets(self.camera_reset_ranges, self.generation)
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
        self._add_preview_controls(pose)
        with server.gui.add_folder("Camera mount"):
            if scene_v2:
                self._add_d415_mount_presets(pose)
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
        if scene_v2:
            self._add_initial_reset_ranges(pose)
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

    def _add_d415_mount_presets(self, starting_pose):
        poses = {
            "Measured calibration": (self.default["position"], self.default["quaternion_xyzw"]),
            "Lab photo estimate": (_D415_LAB_POSITION, look_at_opengl(_D415_LAB_POSITION, _D415_LAB_AIM)),
            "Session start": (starting_pose["position"], starting_pose["quaternion_xyzw"]),
        }
        presets = self.server.gui.add_button_group("Mount pose", tuple(poses))

        @presets.on_click
        async def select_mount(event):
            self.commands.put(("pose", poses[event.target.value]))

    def _add_initial_reset_ranges(self, pose):
        self.scene_reset_ranges = pose.get("initial_scene_ranges", self.scene_sampler.default_ranges)
        gui = self.server.gui
        with gui.add_folder("Initial reset ranges"):
            with gui.add_folder("Camera mount offsets"):
                gui.add_markdown("XYZ uses robot axes. Roll, pitch, and yaw use camera axes.")
                labels = ("XYZ min (m)", "XYZ max (m)", "RPY min (deg)", "RPY max (deg)")
                camera = {
                    name: gui.add_vector3(label, tuple(self.camera_reset_ranges[name]), step=step)
                    for (name, label, step) in zip(_D415_RESET_RANGES, labels, (0.005, 0.005, 1.0, 1.0), strict=True)
                }
            with gui.add_folder("Scene poses", expand_by_default=False):
                use_scene = gui.add_checkbox("Use scene ranges", initial_value=True)
                scene = self._add_scene_range_inputs()
            sample = gui.add_button("Sample initial resets")
            inspect_mount = gui.add_button("Show nominal mount")
            self.reset_status = gui.add_markdown("")
            self.camera_sample_status = gui.add_markdown("")

        @sample.on_click
        async def sample_initial_resets(event):
            scene_ranges = (
                {name: {axis: field.value for axis, field in group.items()} for name, group in scene.items()}
                if use_scene.value
                else None
            )
            self.commands.put(("reset", ({name: field.value for name, field in camera.items()}, scene_ranges)))

        @inspect_mount.on_click
        async def nominal_mount(event):
            self.commands.put(("nominal_mount", None))

    def _add_scene_range_inputs(self):
        gui = self.server.gui
        gui.add_markdown(
            "Board shifts are relative to its nominal center. Part XYZ uses robot axes. "
            "Gripper offsets are relative to the part's grasp frame."
        )
        board = self.scene_reset_ranges["board"]
        fields = {
            "board": {
                "xy_min_m": gui.add_vector2("Board XY min (m)", tuple(board["xy_min_m"]), step=0.005),
                "xy_max_m": gui.add_vector2("Board XY max (m)", tuple(board["xy_max_m"]), step=0.005),
                "yaw_deg": gui.add_vector2("Board yaw min / max (deg)", tuple(board["yaw_deg"]), step=1.0),
            }
        }
        for name in ("part", "gripper"):
            ranges = self.scene_reset_ranges[name]
            title = name.capitalize()
            fields[name] = {
                "xyz_min_m": gui.add_vector3(f"{title} XYZ min (m)", tuple(ranges["xyz_min_m"]), step=0.005),
                "xyz_max_m": gui.add_vector3(f"{title} XYZ max (m)", tuple(ranges["xyz_max_m"]), step=0.005),
                "rpy_min_deg": gui.add_vector3(f"{title} RPY min (deg)", tuple(ranges["rpy_min_deg"]), step=1.0),
                "rpy_max_deg": gui.add_vector3(f"{title} RPY max (deg)", tuple(ranges["rpy_max_deg"]), step=1.0),
            }
        return fields

    def _add_preview_controls(self, pose):
        server = self.server
        label = "Live uniform scene view" if self.uniform else "Live foveated view"
        self.preview = server.gui.add_image(
            np.zeros((256, 256, 3), dtype=np.uint8),
            label="Live D415 view" if self.scene_v2 else label,
            format="png",
        )
        self.retina = FoveatedPreview(server.gui, pose, self.commands) if self.scene_v2 else None
        self.lens_input = server.gui.add_dropdown(
            "Scene lens", tuple(self.lenses), initial_value=self.lens, visible=self.uniform and not self.scene_v2
        )
        self.stream_input = server.gui.add_dropdown(
            "Preview stream", ("rgb", "depth"), initial_value=self.stream, visible=self.scene_v2
        )
        self.renderer_input = server.gui.add_dropdown("Renderer", PREVIEW_RENDERERS, initial_value=self.renderer)
        resolution_options = {label: width for width, label in self.resolutions.items()}
        self.resolution_input = server.gui.add_dropdown(
            "Resolution", tuple(resolution_options), initial_value=self.resolutions[self.resolution]
        )
        self.foveation_input = server.gui.add_slider(
            "Foveation strength", min=0.0, max=2.0, step=0.05, initial_value=self.foveation, visible=not self.uniform
        )
        if self.scene_v2:
            server.gui.add_markdown(
                "Click or drag on the full D415 image to move the foveated sampling point. "
                "The D415 uses separate RGB and depth optics. "
                "Near surfaces are brighter over the 0.25–1.5 m depth display range."
            )
        elif self.uniform:
            server.gui.add_markdown(
                "**Uniform sensor raster**: compare the scene fisheye with the wrist's rectified pinhole lens. "
                "The preview uses the training camera directly, with a fixed viewing direction."
            )
        else:
            server.gui.add_markdown(
                "Foveation: **0 = uniform**, **1 = current recipe**, **2 = stronger**. "
                "Keeps the fisheye lens, camera pose, field of view, and scene fixed."
            )

        @self.lens_input.on_update
        async def lens(event):
            if event.client_id is not None:
                self.commands.put(("lens", event.target.value))

        @self.stream_input.on_update
        async def stream(event):
            if event.client_id is not None:
                self.commands.put(("stream", event.target.value))

        @self.renderer_input.on_update
        async def renderer(event):
            if event.client_id is not None:
                self.commands.put(("renderer", event.target.value))

        @self.resolution_input.on_update
        async def resolution(event):
            if event.client_id is not None:
                self.commands.put(("resolution", resolution_options[event.target.value]))

        @self.foveation_input.on_update
        async def foveation(event):
            if event.client_id is not None:
                self.commands.put(("foveation", float(event.target.value)))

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
        frame = "/retinal_camera" if self.scene_v2 else "/camera_mount"
        self.server.scene.add_line_segments(
            f"{frame}/lens", boundary.astype(np.float32), colors=(240, 180, 50), line_width=2
        )

    def _uniform_eye(self):
        if self.scene_v2:
            return self.env.scene[d415_camera_name(self.stream, self.resolution)]
        return self.env.scene[camera_name(self.lens, self.renderer, self.resolution)]

    def _sample_mount_offsets(self, ranges, generation):
        lower = np.r_[ranges["translation_min_m"], ranges["rotation_min_deg"]]
        upper = np.r_[ranges["translation_max_m"], ranges["rotation_max_deg"]]
        if not np.isfinite([lower, upper]).all() or np.any(lower > upper):
            raise ValueError("Each minimum must be finite and at most its maximum.")
        rng = np.random.default_rng([self.env.cfg.seed, generation])
        return rng.uniform(lower, upper, size=(self.env.num_envs, 6))

    def _reset_scenes(self, ranges):
        camera_ranges, scene_ranges = ranges or (None, None)
        generation = self.generation + 1
        try:
            offsets = self._sample_mount_offsets(camera_ranges, generation) if camera_ranges is not None else None
            if scene_ranges is None:
                self.env.reset()
            else:
                self.reset_status.content = "Generating collision-screened starts…"
                self.scene_sampler.reset(scene_ranges, generation)
                self.scene_reset_ranges = scene_ranges
        except ValueError as error:
            if not self.scene_v2:
                raise
            self.reset_status.content = str(error)
            return False
        if camera_ranges is not None:
            self.camera_reset_ranges = camera_ranges
        if self.scene_v2:
            self.reset_status.content = f"Accepted {self.env.num_envs} initial scenes." if scene_ranges else ""
        self.scene_sampled = scene_ranges is not None
        self.generation = generation
        self.sampled_mount_offsets = offsets
        self.scene_dirty = True
        self.environment.options = self._options()
        self.environment.value = self.environment.options[self.index]
        return True

    def _describe_mount_sample(self, status):
        status["initial_camera_sampled"] = self.sampled_mount_offsets is not None
        if self.sampled_mount_offsets is None:
            self.camera_sample_status.content = "Previewing the nominal mount."
            return
        offsets = self.sampled_mount_offsets[self.index]
        xyz = ", ".join(f"{value:+.3f}" for value in offsets[:3])
        rpy = ", ".join(f"{value:+.1f}" for value in offsets[3:])
        self.camera_sample_status.content = f"Sampled offset · XYZ ({xyz}) m · RPY ({rpy})°"
        status["sampled_camera_offset"] = offsets.tolist()

    def _render_uniform_eye(self):
        eye = self._uniform_eye()
        position, quaternion = self.position, self.quaternion
        if self.sampled_mount_offsets is not None:
            position = position + self.sampled_mount_offsets[:, :3]
            # The inputs use the same OpenCV axes as the mount editor.
            angles = self.sampled_mount_offsets[:, 3:] * (1, -1, -1)
            quaternion = (Rotation.from_quat(quaternion) * Rotation.from_euler("xyz", angles, degrees=True)).as_quat()
        if self.stream == "depth":
            mount = Rotation.from_quat(quaternion)
            position = position + mount.apply(eye.cfg.offset.pos)
            quaternion = (mount * Rotation.from_quat(eye.cfg.offset.rot)).as_quat()
        positions = self.env.scene.env_origins + torch.as_tensor(position, device=self.env.device, dtype=torch.float32)
        orientations = torch.as_tensor(quaternion, device=self.env.device, dtype=torch.float32).expand(
            self.env.num_envs, -1
        )
        eye.set_world_poses(positions, orientations, convention="opengl")
        eye.update(0.0, force_recompute=True)
        return eye

    def _goal_local(self):
        return (goal_position_w(self.env)[self.index] - self.env.scene.env_origins[self.index]).cpu().numpy()

    def _target_local(self):
        position = assembly_variant_context(self.env).apply("held_grasp_middle", self.env.scene["held_asset"])[0]
        return (position[self.index] - self.env.scene.env_origins[self.index]).cpu().numpy()

    def _apply_commands(self):
        saves = []
        while not self.commands.empty():
            action, value = self.commands.get()
            if action == "retina":
                self.retina.update_setting(*value)
                continue
            if action == "pose":
                pose = pose_document(*value)
                self.position = np.asarray(pose["position"])
                self.quaternion = np.asarray(pose["quaternion_xyzw"])
            elif action == "lens":
                if value not in self.lenses:
                    raise ValueError(f"Unknown preview lens: {value}")
                self.lens = value
                self._add_lens_outline()
            elif action == "stream":
                self.stream = value
                self._add_lens_outline()
            elif action == "track":
                self.track_goal = False if self.uniform else bool(value)
            elif action == "renderer":
                self.renderer = value
            elif action == "resolution":
                self.resolution = value
                if self.scene_v2:
                    self._add_lens_outline()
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
                if not self._reset_scenes(value):
                    continue
            elif action == "nominal_mount":
                self.sampled_mount_offsets = None
            elif action == "save":
                saves.append(value)
            self.dirty = True
        return saves

    def tick(self) -> None:
        """Apply queued UI commands and render at most one updated frame."""
        saves = self._apply_commands()
        if not self.dirty:
            if self.retina is not None and self.retina.dirty:
                self.last_status.update(self.retina.render(self.output))
                self._write_status()
            return
        if self.uniform:
            eye = self._render_uniform_eye()
        else:
            sensor_name = "eye_rgb" if self.renderer == "ovrtx_rgb" else "eye"
            if self.resolution == 256:
                sensor_name += "_256"
            eye = self.env.scene[sensor_name]
            apply_native_foveation(eye, self.foveation)
            apply_mount_pose(self.env, self.position, self.quaternion, self.track_goal, eye=eye, render=True)
        if self.scene_dirty:
            self.scene.update(self.index)
            self.scene_dirty = False
        frame = eye.data.output["distance_to_image_plane" if self.stream == "depth" else "rgb"]
        frame = frame.torch if hasattr(frame, "torch") else frame
        frame = frame[self.index]
        if self.stream == "depth":
            depth = frame[..., 0]
            gray = ((1.5 - depth) / (1.5 - 0.25)).clamp(0, 1)
            gray = torch.where(torch.isfinite(depth) & (depth > 0), gray, 0)
            frame = (gray * 255).to(torch.uint8).unsqueeze(-1).expand(-1, -1, 3)
        image = frame[..., :3].cpu().numpy().copy()
        preview = Image.fromarray(image)
        native_height, native_width = image.shape[:2]
        display = image if self.uniform else np.asarray(preview.resize((256, 256), Image.Resampling.NEAREST))
        self.revision += 1
        with self.server.atomic():
            self.preview.image = display
            self.gizmo.position = self.position
            self.gizmo.wxyz = opengl_to_viser(self.quaternion)
            self.position_input.value = tuple(self.position)
            self.rotation_input.value = tuple(self._euler())
            self.track_input.value = self.track_goal
            self.lens_input.value = self.lens
            self.stream_input.value = self.stream
            self.renderer_input.value = self.renderer
            self.resolution_input.value = self.resolutions[self.resolution]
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
                f"{mode} · {self.renderer.upper()} · native {native_width} × {native_height} · "
                + (f"{self.lens} · {self.stream.upper()}" if self.uniform else f"foveation {self.foveation:g}")
            )
            document = pose_document(self.position, self.quaternion)
            overrides = f"env.scene.eye.offset.pos={json.dumps(document['position'], separators=(',', ':'))} "
            overrides += f"env.scene.eye.offset.rot={json.dumps(document['quaternion_xyzw'], separators=(',', ':'))}"
            if self.uniform:
                overrides += " env.scene.eye.camera_calibration=" + json.dumps(
                    self.lenses[self.lens], separators=(",", ":")
                )
                if self.scene_v2:
                    overrides = f"presets=scene_v2 {overrides}"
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
        if self.scene_v2:
            document.update(
                preview_stream=self.stream,
                preview_image_size=[native_height, native_width],
                preview_camera_calibration=eye.cfg.camera_calibration,
                initial_camera_ranges=self.camera_reset_ranges,
                initial_scene_ranges=self.scene_reset_ranges,
            )
        # A small status artifact makes live preview/pose checks reproducible.
        self.output.mkdir(parents=True, exist_ok=True)
        preview.save(self.output / "preview.png")
        if self.retina is not None:
            self.retina.set_camera_frame(frame[..., :3], eye.camera_model)
            document.update(self.retina.render(self.output))
        status = {
            **document,
            "revision": self.revision,
            "generation": self.generation,
            "scene_meshes": len(self.scene.meshes),
        }
        status["retinal_quaternion_xyzw"] = rotations[self.index].cpu().tolist()
        status["optical_position"] = (poses[self.index] - self.env.scene.env_origins[self.index]).cpu().tolist()
        status["goal_position"] = self._goal_local().tolist()
        status["target_position"] = self._target_local().tolist()
        if self.scene_v2:
            status["initial_scene_sampled"] = self.scene_sampled
            self._describe_mount_sample(status)
        self.last_status = status
        self._write_status()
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

    def _write_status(self):
        path = self.output / "status.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.last_status, indent=2) + "\n")
        temporary.replace(path)
