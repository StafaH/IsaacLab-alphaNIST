# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Calibrated camera rigs for the AlphaNIST visual training variants."""

import math

from isaaceye.sensors import FoveatedTiledCameraCfg
from isaaceye.sensors.calibrated_camera import CalibratedTiledCameraCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg

# Basler daA1920-160uc / CIL926 raw lens, measured 2026-09-22 in Dex.
# Intrinsics source: robot-control config/basler/rizon_sharpa_basler_center.yaml,
# SHA256 1d879865b245b03992dd8064182165001fa4e2d93bac06819c9fb071988d7d49.
# Only lens calibration is reused; the mounting pose below belongs to NIST.
BASLER_CALIBRATION = {
    "model": "fisheye",
    "image_size": (1200, 1920),
    "intrinsics": (712.731686803, 711.969733755, 965.703518882, 579.259500623),
    "distortion": (0.000073869126, -0.003871958121, 0.001958585313, -0.000450310583),
    "max_angle_deg": 95.0,
}
# Approved live Viser mount, 2026-10-26; fixation rotates the virtual camera.
CAMERA_POSITION = (0.952871924375799, -0.002001776845551276, 0.3182413508917759)
CAMERA_ROTATION = (
    -0.3217449594376054,
    -0.3209725866355661,
    -0.6291064064246196,
    -0.6306202574453736,
)


# Uniform scene mount selected in Viser on 2026-10-27, independently of the
# foveated task's scene mount. Both uniform baselines use this pinhole view.
UNIFORM_SCENE_POSITION = (0.9856806734606064, -0.0020806314597209548, 0.1920244236394136)
UNIFORM_SCENE_ROTATION = (
    -0.35430813335238026,
    -0.3534575902196423,
    -0.6114458307095961,
    -0.6129171841809686,
)  # OpenGL XYZW

# Approximate placement from Franka's mount guide v1.1, Figure 1 (50 mm
# lateral, 65 mm forward), adapted to Panda's hand frame. The optical axis
# points along hand +Z from its +X side; this is not a measured installation.
WRIST_CAMERA_POSITION = (0.050, 0.0, 0.065)
WRIST_CAMERA_ROTATION = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)  # OpenGL XYZW
# Basler dart daA1920-160uc, serial 41923852, matching the rectified wrist
# stream in dextrah/robots/rizon_sharpa/camera_intrinsics.py at 5c5c3f8df6cd.
# Source: robot-control/config/basler/rizon_sharpa_basler.yaml. The existing
# experiments use the host-rectified pinhole stream, without raw distortion.
# Resize the complete 1920x1200 raster to 128x128 without cropping.
BASLER_WRIST_CALIBRATION = {
    "model": "pinhole",
    "image_size": (1200, 1920),
    "intrinsics": (954.499349, 955.617772, 966.580585, 599.070617),
    "distortion": (0.0, 0.0, 0.0, 0.0, 0.0),
}


FOVEATED_CAMERA_CFG = FoveatedTiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/SceneEye",
    renderer_cfg=NewtonWarpRendererCfg(
        class_type="isaaclab_newton.renderers.newton_variant_warp_renderer:NewtonVariantWarpRenderer",
        enable_textures=False,
        max_distance=5.0,
    ),
    data_types=["rgb"],
    spawn=PinholeCameraCfg(clipping_range=(0.01, 5.0)),
    offset=CameraCfg.OffsetCfg(pos=CAMERA_POSITION, rot=CAMERA_ROTATION, convention="opengl"),
    foveated_res=128,
    foveated_style="warped_cartesian_as_grid",
    ndc_layout="native_grid",
    field_geometry="spherical",
    projection="fisheye_equidistant",
    camera_calibration=BASLER_CALIBRATION,
    cmf_a=0.0075,
    radius_norm=2.0,
    fixed_software_fov=True,
    software_fov_image_height=1200,
    software_fov_image_width=1920,
    retinal_window_reference_side="short",
    update_period=0.0,
)

UNIFORM_SCENE_CAMERA_CFG = CalibratedTiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/SceneEye",
    renderer_cfg=FOVEATED_CAMERA_CFG.renderer_cfg.copy(),
    camera_calibration=BASLER_WRIST_CALIBRATION,
    data_types=["rgb"],
    spawn=PinholeCameraCfg(clipping_range=(0.01, 5.0)),
    offset=CameraCfg.OffsetCfg(pos=UNIFORM_SCENE_POSITION, rot=UNIFORM_SCENE_ROTATION, convention="opengl"),
    width=128,
    height=128,
    update_period=0.0,
)

WRIST_CAMERA_CFG = CalibratedTiledCameraCfg(
    prim_path=(
        "{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/"
        "panda_link4/panda_link5/panda_link6/panda_link7/panda_hand/WristEye"
    ),
    renderer_cfg=UNIFORM_SCENE_CAMERA_CFG.renderer_cfg.copy(),
    camera_calibration=BASLER_WRIST_CALIBRATION,
    update_latest_camera_pose=True,
    data_types=["rgb"],
    spawn=PinholeCameraCfg(clipping_range=(0.005, 5.0)),
    offset=CameraCfg.OffsetCfg(pos=WRIST_CAMERA_POSITION, rot=WRIST_CAMERA_ROTATION, convention="opengl"),
    width=128,
    height=128,
    update_period=0.0,
)
