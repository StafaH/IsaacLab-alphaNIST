# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Calibrated camera rigs and declarative rendering choices for AlphaNIST.

Declare preset alternatives as configuration fields; do not construct preset trees in helper functions.
"""

import math

from isaaceye.sensors import FoveatedTiledCameraCfg
from isaaceye.sensors.calibrated_camera import CalibratedTiledCameraCfg
from isaaclab_newton.renderers import NewtonOptixRendererCfg, NewtonWarpRendererCfg
from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg, preset

from ..renderers.lab_panorama import OptixLabPanoramaRendererCfg, WarpLabPanoramaRendererCfg


@configclass
class FactoryRendererCfg(PresetCfg):
    """Standard renderer selections shared by calibrated color and depth cameras."""

    newton_warp = NewtonWarpRendererCfg(enable_textures=False, max_distance=5.0)
    newton_optix = NewtonOptixRendererCfg(enable_textures=False, max_distance=5.0)
    ovrtx = OVRTXRendererCfg()
    ovrtx_minimal = ovrtx
    realistic_lab = ovrtx
    default = newton_warp


@configclass
class FactoryColorRendererCfg(PresetCfg):
    """Declare appearance first so renderer selectors always choose concrete renderer configs."""

    _lab_warp = WarpLabPanoramaRendererCfg()
    default = FactoryRendererCfg()
    realistic_lab_minimal = FactoryRendererCfg(
        default=_lab_warp,
        newton_warp=_lab_warp,
        newton_optix=OptixLabPanoramaRendererCfg(),
        ovrtx_minimal=OVRTXRendererCfg(
            class_type="isaaclab_tasks.contrib.nist.renderers.ovrtx_lab_panorama:OVRTXLabPanoramaRenderer",
            enable_shadows=True,
        ),
    )


COLOR_CAMERA_DATA_TYPES = preset(default=["rgb"], ovrtx_minimal=["simple_shading_full_mdl"])
COLOR_CAMERA_RENDER_SETTINGS = preset(
    default={},
    realistic_lab_minimal=preset(
        default={},
        ovrtx_minimal={
            "omni:rtx:rt:ambientLight:color": ("Color3f", (1.0, 1.0, 1.0)),
            "omni:rtx:rt:ambientLight:intensity": ("Float", 0.2),
        },
    ),
)

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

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
# Uniform cameras sample the full rectified raster at its native aspect ratio.
BASLER_WRIST_CALIBRATION = {
    "model": "pinhole",
    "image_size": (1200, 1920),
    "intrinsics": (954.499349, 955.617772, 966.580585, 599.070617),
    "distortion": (0.0, 0.0, 0.0, 0.0, 0.0),
}


def _nominal_pinhole(width: int, height: int, horizontal_fov: float, vertical_fov: float) -> dict:
    """Build a centered pinhole from a stream's nominal field of view in degrees."""
    return {
        "model": "pinhole",
        "image_size": (height, width),
        "intrinsics": (
            width / (2 * math.tan(math.radians(horizontal_fov / 2))),
            height / (2 * math.tan(math.radians(vertical_fov / 2))),
            (width - 1) / 2,
            (height - 1) / 2,
        ),
        "distortion": (0.0, 0.0, 0.0, 0.0, 0.0),
    }


def calibrated_raster_height(width: int, calibration: dict) -> int:
    """Choose a raster height that preserves the calibration's aspect ratio."""
    native_height, native_width = calibration["image_size"]
    return max(1, round(width * native_height / native_width))


# On-device 640 × 480 color intrinsics read from D415 105422061670. The
# inverse Brown-Conrady coefficients returned by this profile are all zero.
D415_COLOR_CALIBRATION = {
    "model": "pinhole",
    "image_size": (480, 640),
    "intrinsics": (605.9547119140625, 605.006591796875, 319.029052734375, 249.67617797851562),
    "distortion": (0.0, 0.0, 0.0, 0.0, 0.0),
}
# On-device 1920 × 1080 color intrinsics from the same camera.
D415_HD_COLOR_CALIBRATION = {
    "model": "pinhole",
    "image_size": (1080, 1920),
    "intrinsics": (1363.3980712890625, 1361.2647705078125, 957.8153686523438, 561.7714233398438),
    "distortion": (0.0, 0.0, 0.0, 0.0, 0.0),
}
# Nominal depth optics until a native depth calibration is available.
# https://www.realsenseai.com/products/d415-family/
D415_DEPTH_CALIBRATION = _nominal_pinhole(1280, 720, 65, 40)
# Full-resolution AprilTag capture from 2026-11-18, 30 frames, 0.77 px mean
# corner residual. Fit tag-to-camera directly to the corners and invert it
# before composing with the wrist calibration's base-from-tag transform.
# The resulting Franka-base pose uses OpenGL XYZW.
D415_SCENE_POSITION = (0.417051102, -0.838359139, 0.470519248)
D415_SCENE_ROTATION = (0.4981544718310786, 0.01978322448030471, -0.00795829106543217, 0.8668260562691795)


FOVEATED_CAMERA_CFG = FoveatedTiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/SceneEye",
    renderer_cfg=FactoryRendererCfg().newton_warp,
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

_UNIFORM_CAMERA_WIDTH = 128

UNIFORM_SCENE_CAMERA_CFG = CalibratedTiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/SceneEye",
    renderer_cfg=FOVEATED_CAMERA_CFG.renderer_cfg.copy(),
    camera_calibration=BASLER_WRIST_CALIBRATION,
    data_types=["rgb"],
    spawn=PinholeCameraCfg(clipping_range=(0.01, 5.0)),
    offset=CameraCfg.OffsetCfg(pos=UNIFORM_SCENE_POSITION, rot=UNIFORM_SCENE_ROTATION, convention="opengl"),
    width=_UNIFORM_CAMERA_WIDTH,
    height=calibrated_raster_height(_UNIFORM_CAMERA_WIDTH, BASLER_WRIST_CALIBRATION),
    update_period=0.0,
)

# Keep the calibrated 4:3 field on a whole-patch DINO raster.
_D415_TRAINING_WIDTH = 256

D415_SCENE_CAMERA_CFG = UNIFORM_SCENE_CAMERA_CFG.replace(
    camera_calibration=D415_COLOR_CALIBRATION,
    offset=CameraCfg.OffsetCfg(pos=D415_SCENE_POSITION, rot=D415_SCENE_ROTATION, convention="opengl"),
    width=_D415_TRAINING_WIDTH,
    height=calibrated_raster_height(_D415_TRAINING_WIDTH, D415_COLOR_CALIBRATION),
)

D415_FOVEATED_CAMERA_CFG = FOVEATED_CAMERA_CFG.replace(
    offset=D415_SCENE_CAMERA_CFG.offset.copy(),
    camera_calibration=D415_HD_COLOR_CALIBRATION,
    software_fov_image_height=1080,
    software_fov_image_width=1920,
    projection="pinhole",
)

# The nominal RealSense ROS model puts the depth origin 15 mm to the right of
# the RGB origin in optical coordinates. Both optical axes are nominally parallel.
# realsense-ros/realsense2_description/urdf/_d415.urdf.xacro
D415_DEPTH_CAMERA_CFG = D415_SCENE_CAMERA_CFG.replace(
    prim_path=f"{D415_SCENE_CAMERA_CFG.prim_path}/Depth",
    camera_calibration=D415_DEPTH_CALIBRATION,
    offset=CameraCfg.OffsetCfg(pos=(0.015, 0.0, 0.0), convention="opengl"),
    data_types=["distance_to_image_plane"],
    height=calibrated_raster_height(_D415_TRAINING_WIDTH, D415_DEPTH_CALIBRATION),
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
    width=_UNIFORM_CAMERA_WIDTH,
    height=calibrated_raster_height(_UNIFORM_CAMERA_WIDTH, BASLER_WRIST_CALIBRATION),
    update_period=0.0,
)


_FRANKA_HAND_PATH = (
    "{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/"
    "panda_link4/panda_link5/panda_link6/panda_link7/panda_hand"
)

WRIST_DEPTH_CAMERA_1_CFG = CameraCfg(
    prim_path=f"{_FRANKA_HAND_PATH}/wrist_cam1",
    offset=CameraCfg.OffsetCfg(
        pos=(0.07931555, -0.07018667, 0.03010173),
        rot=(0.34026571, 0.82176648, 0.17996088, -0.42015851),
        convention="world",
    ),
    data_types=["depth"],
    spawn=PinholeCameraCfg(
        focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.001, 20.0)
    ),
    width=128,
    height=128,
    update_period=0.0,
    update_latest_camera_pose=True,
    renderer_cfg=MultiBackendRendererCfg(),
)
WRIST_DEPTH_CAMERA_2_CFG = WRIST_DEPTH_CAMERA_1_CFG.replace(
    prim_path=f"{_FRANKA_HAND_PATH}/wrist_cam2",
    offset=CameraCfg.OffsetCfg(
        pos=(-0.07872713, 0.06727530, 0.02592102),
        rot=(0.81873977, -0.34948727, 0.41952352, 0.17754960),
        convention="world",
    ),
)
