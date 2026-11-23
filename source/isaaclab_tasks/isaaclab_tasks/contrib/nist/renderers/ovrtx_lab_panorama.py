# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Panorama composition for AlphaNIST's synchronous OVRTX Minimal captures."""

from dataclasses import replace

import numpy as np
import warp as wp
from fovi.sensing.projection import CameraModel
from isaaceye.sensors.dense_calibrated_geometry import dense_camera_rays
from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

from .lab_panorama import load_lab_panorama, sample_lab_panorama

_COLOR = "simple_shading_full_mdl"
_DISTANCE = "distance_to_camera"
_DISTANCE_VAR = "DistanceToCameraSD"


def _read_direction_lut(path, width, height):
    """Read the actual OpenGL ray directions used by IsaacEye's native RTX lens."""
    try:
        import Imath
        import OpenEXR
    except ImportError:
        import cv2

        pixels = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.shape != (height, width, 3):
            raise ValueError(f"Invalid AlphaNIST RTX ray direction texture: {path}")
        return np.ascontiguousarray(pixels[..., ::-1])

    image = OpenEXR.InputFile(path)
    try:
        pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
        channels = image.channels(["R", "G", "B"], pixel_type)
    finally:
        image.close()
    return np.stack([np.frombuffer(channel, dtype=np.float32) for channel in channels], axis=-1).reshape(
        height, width, 3
    )


@wp.kernel(enable_backward=False)
def _fill_ovrtx_panorama(
    color: wp.array4d(dtype=wp.uint8),
    tiled_distance: wp.array3d(dtype=wp.float32),
    orientations: wp.array(dtype=wp.quatf),
    rays: wp.array2d(dtype=wp.vec3f),
    num_cols: int,
    texture: wp.Texture2D,
):
    env, row, col = wp.tid()
    tile_row = env // num_cols * rays.shape[0] + row
    tile_col = env % num_cols * rays.shape[1] + col
    # The native distance AOV marks misses with infinity.
    if wp.isfinite(tiled_distance[tile_row, tile_col, 0]):
        return
    opengl = orientations[env] * wp.quatf(0.5, -0.5, -0.5, 0.5)
    rgb = sample_lab_panorama(texture, wp.quat_rotate(opengl, rays[row, col]))
    color[env, row, col, 0] = wp.uint8(rgb[0])
    color[env, row, col, 1] = wp.uint8(rgb[1])
    color[env, row, col, 2] = wp.uint8(rgb[2])


class OVRTXLabPanoramaRenderer(OVRTXRenderer):
    """Use one native render, reading its distance tiles directly as the miss mask."""

    def __init__(self, cfg, *, sim):
        if cfg.async_rendering:
            raise ValueError("AlphaNIST's OVRTX lab panorama requires synchronous rendering.")
        super().__init__(cfg, sim=sim)
        self._panorama = load_lab_panorama(self._device)

    def create_render_data(self, spec):
        if _COLOR not in spec.cfg.data_types:
            raise ValueError(f"AlphaNIST's OVRTX lab panorama requires the {_COLOR!r} camera output.")
        width, height = spec.cfg.width, spec.cfg.height
        prim = self._sim.stage.GetPrimAtPath(spec.camera_prim_paths[0])
        direction_texture = prim.GetAttribute("omni:lensdistortion:lut:rayEnterDirectionTexture")
        lut = direction_texture.Get() if direction_texture else None
        if lut:
            rays = _read_direction_lut(lut.resolvedPath or lut.path, width, height)
        else:
            model = CameraModel.from_config(spec.cfg.camera_calibration).resized((height, width))
            rays = dense_camera_rays(model)[0].numpy()

        if _DISTANCE not in spec.cfg.data_types:
            spec = replace(spec, cfg=spec.cfg.replace(data_types=[*spec.cfg.data_types, _DISTANCE]))
        data = super().create_render_data(spec)
        data.panorama_rays = wp.array(rays, dtype=wp.vec3f, device=self._device)
        data.panorama_orientations = None
        return data

    def update_camera(self, render_data, positions, orientations, intrinsics):
        super().update_camera(render_data, positions, orientations, intrinsics)
        render_data.panorama_orientations = orientations.warp

    def _process_render_frame(self, render_data, frame, output_buffers):
        super()._process_render_frame(render_data, frame, output_buffers)
        color = output_buffers.get(_COLOR)
        if color is None or render_data.panorama_orientations is None:
            return

        distance_var = frame.render_vars[render_data.render_var_keys[_DISTANCE_VAR]]
        with self._map_render_var_to_dlpack(distance_var) as distance:
            if distance.dtype == wp.uint32:
                distance = distance.view(wp.float32)
            wp.launch(
                _fill_ovrtx_panorama,
                (render_data.num_envs, render_data.height, render_data.width),
                [
                    color,
                    distance,
                    render_data.panorama_orientations,
                    render_data.panorama_rays,
                    render_data.num_cols,
                    self._panorama,
                ],
                device=self._device,
            )
