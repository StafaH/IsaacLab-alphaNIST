# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fill camera rays that miss the scene with the lab's floor-matched panorama."""

from pathlib import Path

import numpy as np
import warp as wp
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer
from PIL import Image

from isaaclab.sim import GroundPlaneCfg, get_current_stage
from isaaclab.sim.spawners.from_files.from_files import spawn_ground_plane
from isaaclab.utils import configclass

from .realistic_lighting import _configure_floor

_LAB_PANORAMA = Path(__file__).resolve().parents[1] / "assets" / "realistic_lab" / "lab_reference_floor.png"


def load_lab_panorama(device) -> wp.Texture2D:
    """Upload the shared equirectangular RGB texture with bilinear filtering."""
    with Image.open(_LAB_PANORAMA) as image:
        pixels = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    return wp.Texture2D(pixels, address_mode_u=wp.TextureAddressMode.WRAP, device=device)


@wp.func
def sample_lab_panorama(texture: wp.Texture2D, world_ray: wp.vec3f) -> wp.vec3ui:
    x, y, z = world_ray[0], world_ray[1], world_ray[2]
    # Align the panorama's floor and walls to the measured camera view (9° yaw).
    u = wp.atan2(y, -x) * (0.5 / wp.pi) + 0.475
    v = 0.5 - wp.atan2(z, wp.sqrt(x * x + y * y)) / wp.pi
    rgb = wp.texture_sample(texture, wp.vec2f(u, v), dtype=wp.vec4f)
    return wp.vec3ui(wp.uint32(rgb[0] * 255.0 + 0.5), wp.uint32(rgb[1] * 255.0 + 0.5), wp.uint32(rgb[2] * 255.0 + 0.5))


def spawn_lab_panorama_ground(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Hide the floor's visual mesh before renderer import while retaining its collider."""
    prim = spawn_ground_plane(prim_path, cfg, translation, orientation, **kwargs)
    _configure_floor(get_current_stage(), prim_path, cfg.panorama_floor)
    return prim


@configclass
class LabPanoramaGroundCfg(GroundPlaneCfg):
    func = spawn_lab_panorama_ground
    panorama_floor: bool = True


@wp.kernel(enable_backward=False)
def _fill_warp_panorama(
    color: wp.array3d(dtype=wp.uint32),
    transforms: wp.array(dtype=wp.transformf),
    rays: wp.array4d(dtype=wp.vec3f),
    texture: wp.Texture2D,
):
    env, row, col = wp.tid()
    # Newton writes opaque alpha for geometry and the configured clear alpha for a miss.
    if color[env, row, col] >> wp.uint32(24) != wp.uint32(0):
        return
    ray = rays[row, col, 0, 1]
    if wp.length_sq(ray) == 0.0:
        return
    rgb = sample_lab_panorama(texture, wp.transform_vector(transforms[env], ray))
    color[env, row, col] = wp.uint32(0xFF000000) | (rgb[2] << wp.uint32(16)) | (rgb[1] << wp.uint32(8)) | rgb[0]


@configclass
class WarpLabPanoramaRendererCfg(NewtonWarpRendererCfg):
    class_type = "{DIR}.lab_panorama:WarpLabPanoramaRenderer"
    enable_shadows = True
    enable_textures = True


class WarpLabPanoramaRenderer(NewtonWarpRenderer):
    """Composite the panorama in place after one Warp render."""

    def initialize(self):
        super().initialize()
        self._panorama = load_lab_panorama(self.backend.device)

    def set_outputs(self, render_data, output_data):
        super().set_outputs(render_data, output_data)
        render_data.clear_color &= 0x00FFFFFF

    def _launch_render(self, render_data):
        super()._launch_render(render_data)
        color = render_data.outputs.color_image
        if color is not None:
            wp.launch(
                _fill_warp_panorama,
                color.shape,
                [color, render_data.camera_transforms, render_data.camera_rays, self._panorama],
                device=render_data.device,
            )
