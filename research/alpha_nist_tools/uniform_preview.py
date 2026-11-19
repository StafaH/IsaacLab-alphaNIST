# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Uniform preview cameras using exactly the training sensor and lens models."""

from isaaclab_tasks.contrib.nist.config.camera_cfg import (
    BASLER_CALIBRATION,
    BASLER_WRIST_CALIBRATION,
    D415_COLOR_CALIBRATION,
    D415_HD_COLOR_CALIBRATION,
    calibrated_raster_height,
)

PREVIEW_LENSES = {
    "basler_fisheye": BASLER_CALIBRATION,
    "basler_wrist_pinhole": BASLER_WRIST_CALIBRATION,
}
D415_PREVIEW_LENSES = {"realsense_d415": D415_COLOR_CALIBRATION}

PREVIEW_RESOLUTIONS = {128: "128", 256: "256"}
D415_PREVIEW_RESOLUTIONS = {
    **PREVIEW_RESOLUTIONS,
    "native": "Native (640 × 480 RGB)",
    "hd": "Full HD (1920 × 1080 RGB)",
}
D415_SENSOR_NAMES = {"rgb": "eye", "depth": "depth_eye"}


def camera_name(lens, renderer, resolution):
    if (lens, renderer, resolution) == ("basler_fisheye", "newton", 128):
        return "eye"
    return f"eye_{lens}_{renderer}_{resolution}"


def configure_cameras(cfg):
    """Keep lens/backend choices resident so switching preserves the sampled scene."""
    original = cfg.scene.eye.copy()
    for lens, calibration in PREVIEW_LENSES.items():
        for resolution in PREVIEW_RESOLUTIONS:
            name = camera_name(lens, "newton", resolution)
            setattr(
                cfg.scene,
                name,
                original.replace(
                    prim_path=f"{{ENV_REGEX_NS}}/Preview_{name}",
                    camera_calibration=calibration,
                    update_latest_camera_pose=True,
                    width=resolution,
                    height=calibrated_raster_height(resolution, calibration),
                    renderer_cfg=original.renderer_cfg.copy(),
                ),
            )


def d415_camera_name(stream, resolution):
    name = D415_SENSOR_NAMES[stream]
    if stream == "depth" and resolution == "hd":
        resolution = "native"
    return name if resolution == 256 else f"{name}_{resolution}"


def configure_d415_cameras(cfg):
    """Keep both imagers and their preview sizes resident in the same scene."""
    for stream, name in D415_SENSOR_NAMES.items():
        camera = getattr(cfg.scene, name)
        camera.update_latest_camera_pose = True
        for resolution in (128, "native"):
            width = camera.camera_calibration["image_size"][1] if resolution == "native" else resolution
            setattr(
                cfg.scene,
                d415_camera_name(stream, resolution),
                camera.replace(
                    prim_path=f"{camera.prim_path}_{resolution}",
                    width=width,
                    height=calibrated_raster_height(width, camera.camera_calibration),
                    renderer_cfg=camera.renderer_cfg.copy(),
                ),
            )
    cfg.scene.eye_hd = cfg.scene.eye.replace(
        prim_path=f"{cfg.scene.eye.prim_path}_hd",
        camera_calibration=D415_HD_COLOR_CALIBRATION,
        width=D415_HD_COLOR_CALIBRATION["image_size"][1],
        height=D415_HD_COLOR_CALIBRATION["image_size"][0],
        renderer_cfg=cfg.scene.eye.renderer_cfg.copy(),
    )
