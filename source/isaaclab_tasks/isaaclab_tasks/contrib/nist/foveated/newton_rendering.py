# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""AlphaNIST rendering through Newton's native body-variant camera."""

import newton
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer

from isaaclab.renderers import RenderBufferKind


class _SensorCameraAdapter:
    """Bridge Isaac Lab's single-camera buffer layout to SensorCamera views.

    All reshapes alias persistent buffers. Native body selection and scene-data
    synchronization remain owned by Isaac Lab and Newton.
    """

    def __init__(self, model, cfg):
        self.model = model
        self.default_render_config = newton.sensors.SensorCamera.RenderConfig(
            enable_textures=cfg.enable_textures,
            enable_shadows=cfg.enable_shadows,
            enable_ambient_lighting=cfg.enable_ambient_lighting,
            enable_backface_culling=cfg.enable_backface_culling,
            max_distance=cfg.max_distance,
            render_order={
                "tiled": newton.sensors.SensorCamera.RenderOrder.TILED,
                "pixel_priority": newton.sensors.SensorCamera.RenderOrder.PIXEL_PRIORITY,
                "view_priority": newton.sensors.SensorCamera.RenderOrder.VIEW_PRIORITY,
            }[cfg.render_order],
            tile_width=cfg.tile_rendering_width,
            tile_height=cfg.tile_rendering_height,
            block_dim=cfg.kernel_block_dim,
        )
        self.sensor = newton.sensors.SensorCamera(
            model,
            default_render_config=self.default_render_config,
            load_textures=cfg.enable_textures,
        )
        self.utils = self.sensor
        if cfg.create_default_light:
            self.sensor.create_default_light(enable_shadows=cfg.enable_shadows)

    def update(self, state, camera_transforms, camera_rays, *, kernel_block_dim=64, **outputs):
        self.default_render_config.block_dim = kernel_block_dim
        clear_data = outputs.pop("clear_data", None)
        converted = {
            name: value.reshape((value.shape[0], value.shape[2], value.shape[3])) if value is not None else None
            for name, value in outputs.items()
        }
        color = outputs["color_image"]
        height, width = color.shape[2:]
        self.sensor.update(
            state,
            camera_transforms.flatten(),
            camera_rays.reshape((height, width, 1, 2)),
            clear_data=clear_data,
            **converted,
        )


class NistVariantNewtonRenderer(NewtonWarpRenderer):
    """Render native selected variants without maintaining a second visual model."""

    def initialize(self):
        self.backend = self._sim.get_or_create_backend(self.newton_cfg)
        self._scene_data_provider = self._sim.get_scene_data_provider()
        self._transform_mapping = self._scene_data_provider.create_mapping(list(self.backend.model.body_label))
        self.newton_sensor = _SensorCameraAdapter(self.backend.model, self.cfg)

    def supported_output_types(self):
        outputs = super().supported_output_types()
        return {key: outputs[key] for key in (RenderBufferKind.RGB, RenderBufferKind.RGBA)}
