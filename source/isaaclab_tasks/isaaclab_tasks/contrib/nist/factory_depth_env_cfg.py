# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot-agnostic observations for the full-range Factory depth task.

Declare camera rigs in ``config/camera_cfg.py`` and bind their scenes in robot-specific configurations.
"""

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from .factory_variant_env_cfg import FactoryVariantEnvCfg, FactoryVariantObservationsCfg
from .mdp.depth import factory_depth_image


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

    observations: FactoryDepthObservationsCfg = FactoryDepthObservationsCfg()
