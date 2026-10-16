# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Controlled reset-mixture and four-camera Factory distillation experiments."""

import copy

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils.configclass import configclass

from .config.agents.models import SimBaModelCfg
from .config.agents.rsl_rl_depth_distillation_cfg import (
    FactoryDepthMixedDistillationRunnerCfg,
    FactoryDepthThirdPersonDistillationRunnerCfg,
)
from .factory_depth_env_cfg import (
    FactoryDepthObservationsCfg,
    FactoryDepthSceneCfg,
    FactoryDepthThirdPersonEnvCfg,
    FactoryDepthThirdPersonObservationsCfg,
    FactoryDepthThirdPersonReachEnvCfg,
    FactoryDepthThirdPersonSceneCfg,
    _configure_reach_training,
    _depth_camera,
)
from .mdp.depth import factory_depth_image


@configclass
class FactoryDepthReachInsertionMixtureEnvCfg(FactoryDepthThirdPersonEnvCfg):
    """Sample pickup/random/near-goal starts with probabilities 0.3/0.3/0.4."""

    def __post_init__(self) -> None:
        super().__post_init__()
        weights = {"start_pick": 0.3, "start_random": 0.3, "grasped_near_goal": 0.4}
        _configure_reach_training(self, tuple(weights))
        self.events.reset_strategies.params.update(
            state_table_size=6144, joint_cell_balance=True, reset_label_weights=weights
        )


@configclass
class FactoryDepthReachGraspInsertionMixtureEnvCfg(FactoryDepthThirdPersonEnvCfg):
    """Keep 60% reach starts and split the remainder between grasped phases."""

    def __post_init__(self) -> None:
        super().__post_init__()
        weights = {"start_pick": 0.3, "start_random": 0.3, "grasped_near_goal": 0.2, "start_near_grasped": 0.2}
        _configure_reach_training(self, tuple(weights))
        self.events.reset_strategies.params.update(
            state_table_size=8192, joint_cell_balance=True, reset_label_weights=weights
        )


@configclass
class FactoryDepthFourCameraSceneCfg(FactoryDepthThirdPersonSceneCfg):
    """Add an external camera across Y=0, re-aimed at the baseline workspace."""

    # Mirror the baseline position; aim at its optical-axis/table intersection
    # (0.519385, 0.139319, 0) [m] with world +Z as the up reference. XYZW.
    second_third_person_camera: CameraCfg = _depth_camera(
        "{ENV_REGEX_NS}/front_cam2",
        (0.72157856, -0.50095852, 0.37205567),
        (-0.20189197, 0.14796392, 0.78090061, 0.57231158),
        512,
    )


@configclass
class FactoryDepthFourCameraObservationsCfg(FactoryDepthThirdPersonObservationsCfg):
    """Expose the fourth depth view with the same preprocessing as the baseline."""

    @configclass
    class SecondThirdPersonDepthCfg(ObservationGroupCfg):
        image = ObservationTermCfg(
            func=factory_depth_image, params={"sensor_cfg": SceneEntityCfg("second_third_person_camera")}
        )

    second_third_person_depth: SecondThirdPersonDepthCfg = SecondThirdPersonDepthCfg()


@configclass
class FactoryDepthFourCameraReachEnvCfg(FactoryDepthThirdPersonReachEnvCfg):
    """Four-camera counterpart of the three-camera reach task."""

    scene: FactoryDepthFourCameraSceneCfg = FactoryDepthFourCameraSceneCfg()
    observations: FactoryDepthFourCameraObservationsCfg = FactoryDepthFourCameraObservationsCfg()


@configclass
class FactoryDepthFourCameraDistillationRunnerCfg(FactoryDepthThirdPersonDistillationRunnerCfg):
    """Add an independent depth encoder while preserving privileged teacher inputs."""

    obs_groups = {
        "student": ["proprio", "wrist_depth_1", "wrist_depth_2", "third_person_depth", "second_third_person_depth"],
        "teacher": ["policy", "perception"],
    }
    student: SimBaModelCfg = copy.deepcopy(FactoryDepthThirdPersonDistillationRunnerCfg().student)
    student.encoder_cfg["second_third_person_depth"] = SimBaModelCfg.DepthEncoderCfg()


@configclass
class FactoryDepthFourCameraReachInsertionMixtureEnvCfg(FactoryDepthReachInsertionMixtureEnvCfg):
    """Combine the fourth view with the controlled 30/30/40 reset mixture."""

    scene: FactoryDepthFourCameraSceneCfg = FactoryDepthFourCameraSceneCfg()
    observations: FactoryDepthFourCameraObservationsCfg = FactoryDepthFourCameraObservationsCfg()


@configclass
class FactoryDepthThirdPersonMixedDistillationRunnerCfg(FactoryDepthThirdPersonDistillationRunnerCfg):
    """Use the experimental episode mixture with three-camera observations."""

    algorithm: FactoryDepthMixedDistillationRunnerCfg.MixedAlgorithmCfg = (
        FactoryDepthMixedDistillationRunnerCfg.MixedAlgorithmCfg(
            num_learning_epochs=2, learning_rate=1.0e-4, gradient_length=8, teacher_rollout_prob=0.25
        )
    )


@configclass
class FactoryDepthWristReachInsertionMixtureEnvCfg(FactoryDepthReachInsertionMixtureEnvCfg):
    """Use the same 30/30/40 reset mixture with only the two wrist cameras."""

    scene: FactoryDepthSceneCfg = FactoryDepthSceneCfg()
    observations: FactoryDepthObservationsCfg = FactoryDepthObservationsCfg()


@configclass
class FactoryDepthFourCameraMixedDistillationRunnerCfg(FactoryDepthFourCameraDistillationRunnerCfg):
    """Collect mixed episodes with four-camera student observations."""

    algorithm: FactoryDepthMixedDistillationRunnerCfg.MixedAlgorithmCfg = (
        FactoryDepthMixedDistillationRunnerCfg.MixedAlgorithmCfg(
            num_learning_epochs=2, learning_rate=1.0e-4, gradient_length=8, teacher_rollout_prob=0.25
        )
    )
