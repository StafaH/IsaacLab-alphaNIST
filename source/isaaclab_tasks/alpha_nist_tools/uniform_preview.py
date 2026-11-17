# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Uniform preview cameras using exactly the training sensor and lens models."""

from isaaclab_tasks.contrib.nist.foveated.config import BASLER_CALIBRATION
from isaaclab_tasks.contrib.nist.foveated.uniform import BASLER_WRIST_CALIBRATION

PREVIEW_LENSES = {
    "basler_fisheye": BASLER_CALIBRATION,
    "basler_wrist_pinhole": BASLER_WRIST_CALIBRATION,
}


def camera_name(lens, renderer, resolution):
    if (lens, renderer, resolution) == ("basler_fisheye", "newton", 128):
        return "eye"
    return f"eye_{lens}_{renderer}_{resolution}"


def configure_cameras(cfg, export_directory):
    """Keep lens/backend choices resident so switching preserves the sampled scene."""
    original = cfg.scene.eye.copy()
    for lens, calibration in PREVIEW_LENSES.items():
        for renderer, data_type in (("newton", "rgb"),):
            for resolution in (128, 256):
                name = camera_name(lens, renderer, resolution)
                renderer_cfg = original.renderer_cfg.copy()
                setattr(
                    cfg.scene,
                    name,
                    original.replace(
                        prim_path=f"{{ENV_REGEX_NS}}/Preview_{name}",
                        camera_calibration=calibration,
                        update_latest_camera_pose=True,
                        width=resolution,
                        height=resolution,
                        renderer_cfg=renderer_cfg,
                        data_types=[data_type],
                    ),
                )
