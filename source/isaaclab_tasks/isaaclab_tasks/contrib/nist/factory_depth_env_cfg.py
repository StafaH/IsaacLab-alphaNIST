# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in full-range Factory task with two wrist-depth views."""

import isaaclab.sim as sim_utils
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from .factory_variant_env_cfg import FactoryVariantEnvCfg, FactoryVariantObservationsCfg
from .factory_variant_scene_cfg import FactoryVariantSceneCfg
from .mdp.depth import factory_depth_image

_HAND_PATH = (
    "{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/"
    "panda_link4/panda_link5/panda_link6/panda_link7/panda_hand"
)


def _wrist_camera(
    name: str, position: tuple[float, float, float], rotation: tuple[float, float, float, float]
) -> CameraCfg:
    return CameraCfg(
        prim_path=f"{_HAND_PATH}/{name}",
        offset=CameraCfg.OffsetCfg(pos=position, rot=rotation, convention="world"),
        data_types=["depth"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.001, 20.0)
        ),
        width=128,
        height=128,
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=MultiBackendRendererCfg(),
    )


@configclass
class FactoryDepthSceneCfg(FactoryVariantSceneCfg):
    """Two calibrated hand-mounted cameras rendering 128×128 depth images."""

    num_envs: int = 16
    wrist_camera_1: CameraCfg = _wrist_camera(
        "wrist_cam1", (0.07931555, -0.07018667, 0.03010173), (0.34026571, 0.82176648, 0.17996088, -0.42015851)
    )
    wrist_camera_2: CameraCfg = _wrist_camera(
        "wrist_cam2", (-0.07872713, 0.06727530, 0.02592102), (0.81873977, -0.34948727, 0.41952352, 0.17754960)
    )


@configclass
class FactoryDepthObservationsCfg(FactoryVariantObservationsCfg):
    """Retain privileged policy/geometry groups and add deployment-available inputs."""

    @configclass
    class ProprioCfg(ObservationGroupCfg):
        joint_pos = FactoryVariantObservationsCfg.PolicyCfg().joint_pos
        prev_action = FactoryVariantObservationsCfg.PolicyCfg().prev_action
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class WristDepth1Cfg(ObservationGroupCfg):
        image = ObservationTermCfg(func=factory_depth_image, params={"sensor_cfg": SceneEntityCfg("wrist_camera_1")})
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class WristDepth2Cfg(ObservationGroupCfg):
        image = ObservationTermCfg(func=factory_depth_image, params={"sensor_cfg": SceneEntityCfg("wrist_camera_2")})
        enable_corruption = False
        concatenate_terms = True

    proprio: ProprioCfg = ProprioCfg()
    wrist_depth_1: WristDepth1Cfg = WristDepth1Cfg()
    wrist_depth_2: WristDepth2Cfg = WristDepth2Cfg()


@configclass
class FactoryDepthEnvCfg(FactoryVariantEnvCfg):
    """Add wrist depth to the vanilla variant task without changing resets or control."""

    scene: FactoryDepthSceneCfg = FactoryDepthSceneCfg()
    observations: FactoryDepthObservationsCfg = FactoryDepthObservationsCfg()


@configclass
class FactorySharedDecoderEnvCfg(FactoryDepthEnvCfg):
    """Expose terminal observations for branch-correct timeout bootstrapping."""

    compute_final_obs: bool = True
