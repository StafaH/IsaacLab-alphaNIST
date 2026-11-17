# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed dense scene and wrist cameras for motor-only AlphaNIST PPO."""

from __future__ import annotations

import math

import torch
from isaaceye.learning.dino import FrozenDino
from isaaceye.sensors.calibrated_camera import CalibratedTiledCameraCfg

from isaaclab.managers import ManagerTermBase
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.configclass import configclass

from .config import FactoryFoveatedEnvCfg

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


class UniformDinoTokens(ManagerTermBase):
    """Share one frozen encoder across views, keeping scene-then-wrist token order."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.cameras = [env.scene[name] for name in cfg.params["camera_names"]]
        self.encoder = (
            FrozenDino(**{key: cfg.params[key] for key in ("reference", "checksum", "batch_size")})
            .to(env.device)
            .eval()
        )

    def __call__(self, env, reference: str, checksum: str | None, batch_size: int, camera_names: tuple):
        # Force a capture after selective resets at the same physics timestamp.
        # Body-attached Camera poses are resolved by the native sensor backend.
        tokens = []
        for camera in self.cameras:
            camera.update(0.0, force_recompute=True)
            image = camera.data.output["rgb"]
            tokens.append(self.encoder(image.torch if hasattr(image, "torch") else image))
        return torch.cat(tokens, dim=1)


@configclass
class FactoryUniformSceneEnvCfg(FactoryFoveatedEnvCfg):
    """Uniform physical Basler raster at the approved fixed scene mount."""

    def __post_init__(self):
        super().__post_init__()
        renderer = self.scene.eye.renderer_cfg.copy()
        self.scene.eye = CalibratedTiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/SceneEye",
            renderer_cfg=renderer,
            camera_calibration=BASLER_WRIST_CALIBRATION,
            data_types=["rgb"],
            spawn=PinholeCameraCfg(clipping_range=(0.01, 5.0)),
            offset=CameraCfg.OffsetCfg(pos=UNIFORM_SCENE_POSITION, rot=UNIFORM_SCENE_ROTATION, convention="opengl"),
            width=128,
            height=128,
            update_period=0.0,
        )
        self.observations.proprio.gaze = None
        self.observations.vision.tokens.func = UniformDinoTokens
        self.observations.vision.tokens.params["camera_names"] = ("eye",)


@configclass
class FactoryUniformWristSceneEnvCfg(FactoryUniformSceneEnvCfg):
    """Add a rigid hand-mounted Basler RGB optical camera; keep assembly physics."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.wrist_eye = CalibratedTiledCameraCfg(
            prim_path=(
                "{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/"
                "panda_link3/panda_link4/panda_link5/panda_link6/panda_link7/panda_hand/WristEye"
            ),
            renderer_cfg=self.scene.eye.renderer_cfg.copy(),
            camera_calibration=BASLER_WRIST_CALIBRATION,
            update_latest_camera_pose=True,
            data_types=["rgb"],
            spawn=PinholeCameraCfg(clipping_range=(0.005, 5.0)),
            offset=CameraCfg.OffsetCfg(pos=WRIST_CAMERA_POSITION, rot=WRIST_CAMERA_ROTATION, convention="opengl"),
            width=128,
            height=128,
            update_period=0.0,
        )
        self.observations.vision.tokens.params["camera_names"] = ("eye", "wrist_eye")
