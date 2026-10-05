# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Factory variant scenes and observations for depth-policy distillation."""

from isaaclab_newton.renderers import NewtonWarpRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from . import mdp
from .factory_variant_env_cfg import FactoryVariantEnvCfg, FactoryVariantObservationsCfg
from .factory_variant_scene_cfg import FactoryVariantSceneCfg
from .mdp.depth import factory_depth_image
from .utils import SamplerCfg, UniformSamplingStrategyCfg

_PANDA_HAND_PRIM_PATH = (
    "{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/"
    "panda_link4/panda_link5/panda_link6/panda_link7/panda_hand"
)


def _depth_camera(
    prim_path: str, position: tuple[float, float, float], rotation: tuple[float, float, float, float], resolution: int
) -> CameraCfg:
    return CameraCfg(
        prim_path=prim_path,
        offset=CameraCfg.OffsetCfg(pos=position, rot=rotation, convention="world"),
        data_types=["depth"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.001, 20.0)
        ),
        width=resolution,
        height=resolution,
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=MultiBackendRendererCfg(default=NewtonWarpRendererCfg(), newton_renderer=NewtonWarpRendererCfg()),
    )


@configclass
class FactoryDepthSceneCfg(FactoryVariantSceneCfg):
    """Variant scene with two depth cameras attached to the Panda hand."""

    num_envs: int = 16
    # The calibrated tool frame is 0.1034 m beyond panda_hand along hand Z.
    wrist_camera_1: CameraCfg = _depth_camera(
        f"{_PANDA_HAND_PRIM_PATH}/wrist_cam1",
        (0.07931555, -0.07018667, 0.03010173),
        (0.34026571, 0.82176648, 0.17996088, -0.42015851),
        128,
    )
    wrist_camera_2: CameraCfg = _depth_camera(
        f"{_PANDA_HAND_PRIM_PATH}/wrist_cam2",
        (-0.07872713, 0.06727530, 0.02592102),
        (0.81873977, -0.34948727, 0.41952352, 0.17754960),
        512,
    )


@configclass
class FactoryDepthThirdPersonSceneCfg(FactoryDepthSceneCfg):
    """Add the provisional external depth-camera pose to the wrist-camera scene."""

    third_person_camera: CameraCfg = _depth_camera(
        "{ENV_REGEX_NS}/front_cam1",
        (0.72157856, 0.50095852, 0.37205567),
        # T_base_external_camera rotation converted from ROS optical to Isaac Lab's world camera convention.
        (0.27427253, 0.23769648, -0.79060024, 0.49317965),
        512,
    )


@configclass
class FactoryDepthObservationsCfg(FactoryVariantObservationsCfg):
    """Keep checkpoint-compatible teacher groups and add deployable student groups."""

    @configclass
    class ProprioCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos, history_length=5)
        prev_action = ObsTerm(func=mdp.last_action, history_length=5)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class WristDepth1Cfg(ObsGroup):
        image = ObsTerm(func=factory_depth_image, params={"sensor_cfg": SceneEntityCfg("wrist_camera_1")})

    @configclass
    class WristDepth2Cfg(ObsGroup):
        image = ObsTerm(func=factory_depth_image, params={"sensor_cfg": SceneEntityCfg("wrist_camera_2")})

    proprio: ProprioCfg = ProprioCfg()
    wrist_depth_1: WristDepth1Cfg = WristDepth1Cfg()
    wrist_depth_2: WristDepth2Cfg = WristDepth2Cfg()


@configclass
class FactoryDepthThirdPersonObservationsCfg(FactoryDepthObservationsCfg):
    """Add an optional external camera observation group."""

    @configclass
    class ThirdPersonDepthCfg(ObsGroup):
        image = ObsTerm(func=factory_depth_image, params={"sensor_cfg": SceneEntityCfg("third_person_camera")})

    third_person_depth: ThirdPersonDepthCfg = ThirdPersonDepthCfg()


@configclass
class FactoryDepthEnvCfg(FactoryVariantEnvCfg):
    """Two-camera depth student with an unchanged privileged teacher."""

    scene: FactoryDepthSceneCfg = FactoryDepthSceneCfg()
    observations: FactoryDepthObservationsCfg = FactoryDepthObservationsCfg()


@configclass
class FactoryDepthUniformEnvCfg(FactoryDepthEnvCfg):
    """Two-camera depth task with uniform sampling across the full reset bank."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.events.reset_strategies.params["sampling"] = SamplerCfg(
            strategies=[UniformSamplingStrategyCfg(weight=1.0)], eps=0.0
        )


@configclass
class FactoryDepthThirdPersonEnvCfg(FactoryDepthEnvCfg):
    """Three-camera depth student with a provisional external viewpoint."""

    scene: FactoryDepthThirdPersonSceneCfg = FactoryDepthThirdPersonSceneCfg()
    observations: FactoryDepthThirdPersonObservationsCfg = FactoryDepthThirdPersonObservationsCfg()


@configclass
class FactoryDepthInsertionEnvCfg(FactoryDepthEnvCfg):
    """Collect grasped near-goal starts for focused insertion training."""

    def __post_init__(self) -> None:
        super().__post_init__()
        choice = self.events.reset_strategies.params["reset_term"].params["terms"]["reset_strategies"].params
        choice["terms"] = {"grasped_near_goal": choice["terms"]["grasped_near_goal"]}


@configclass
class FactoryDepthThreePhaseEnvCfg(FactoryDepthEnvCfg):
    """Train on near-goal grasped, near-assembled, and assembled starts."""

    def __post_init__(self) -> None:
        super().__post_init__()
        choice = self.events.reset_strategies.params["reset_term"].params["terms"]["reset_strategies"].params
        choice["terms"] = {
            name: choice["terms"][name] for name in ("grasped_near_goal", "start_near_assembled", "start_assembled")
        }


def _configure_reach_training(
    cfg: FactoryDepthEnvCfg, reset_names: tuple[str, ...] = ("start_pick", "start_random")
) -> None:
    """Balance selected reset strategies and NIST insert assets for student training."""
    cfg.events.assembly_variants.params["variant_names"] = (
        "rod_insert_12mm",
        "rod_insert_16mm",
        "peg_insert_12mm",
        "peg_insert_16mm",
    )
    reset = cfg.events.reset_strategies.params
    reset["state_table_size"] = 4096
    reset["sampling"] = SamplerCfg(strategies=[UniformSamplingStrategyCfg(weight=1.0)], eps=0.0)
    scene_reset = reset["reset_term"]
    choice = scene_reset.params["terms"]["reset_strategies"].params
    choice["terms"] = {name: choice["terms"][name] for name in reset_names}


@configclass
class FactoryDepthReachEnvCfg(FactoryDepthEnvCfg):
    """Train a two-wrist depth student on balanced pickup and random starts."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _configure_reach_training(self)


@configclass
class FactoryDepthThirdPersonReachEnvCfg(FactoryDepthThirdPersonEnvCfg):
    """Train a three-camera depth student on balanced pickup and random starts."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _configure_reach_training(self)


@configclass
class FactoryDepthThirdPersonReachInsertionEnvCfg(FactoryDepthThirdPersonEnvCfg):
    """Train a three-camera student on reach and grasped near-goal starts."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _configure_reach_training(self, ("start_pick", "start_random", "grasped_near_goal"))


@configclass
class FactoryDepthThirdPersonInsertionEnvCfg(FactoryDepthThirdPersonEnvCfg):
    """Focused insertion training with the provisional external camera."""

    def __post_init__(self) -> None:
        super().__post_init__()
        choice = self.events.reset_strategies.params["reset_term"].params["terms"]["reset_strategies"].params
        choice["terms"] = {"grasped_near_goal": choice["terms"]["grasped_near_goal"]}
