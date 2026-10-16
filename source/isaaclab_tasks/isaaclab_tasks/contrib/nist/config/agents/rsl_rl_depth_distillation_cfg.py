# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Distillation configs for Factory wrist-depth students."""

import copy

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlMLPModelCfg

from .models import SimBaModelCfg
from .rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg


def _student_model(include_third_person: bool = False, init_std: float = 0.1) -> SimBaModelCfg:
    encoders = {
        "wrist_depth_1": SimBaModelCfg.DepthEncoderCfg(),
        "wrist_depth_2": SimBaModelCfg.DepthEncoderCfg(),
    }
    if include_third_person:
        encoders["third_person_depth"] = SimBaModelCfg.DepthEncoderCfg()
    return SimBaModelCfg(
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=init_std, std_type="scalar"),
        obs_normalization=True,
        hidden_dim=256,
        num_blocks=2,
        expansion_factor=4,
        activation="swish",
        encoder_cfg=encoders,
    )


@configclass
class FactoryDepthDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """Distill a checkpoint-compatible variant teacher into a two-camera student."""

    num_steps_per_env = 32
    max_iterations = 15000
    save_interval = 200
    experiment_name = "factory_depth"
    obs_groups = {"student": ["proprio", "wrist_depth_1", "wrist_depth_2"], "teacher": ["policy", "perception"]}
    student: SimBaModelCfg = _student_model()
    teacher: SimBaModelCfg = copy.deepcopy(FactoryVariantPPORunnerCfg().actor)
    algorithm = RslRlDistillationAlgorithmCfg(num_learning_epochs=2, learning_rate=1.0e-4, gradient_length=8)


@configclass
class FactoryDepthThirdPersonDistillationRunnerCfg(FactoryDepthDistillationRunnerCfg):
    """Distill with the provisional third-person camera in addition to both wrists."""

    experiment_name = "factory_depth_third_person"
    obs_groups = {
        "student": ["proprio", "wrist_depth_1", "wrist_depth_2", "third_person_depth"],
        "teacher": ["policy", "perception"],
    }
    student: SimBaModelCfg = _student_model(include_third_person=True)


@configclass
class FactoryDepthMixedDistillationRunnerCfg(FactoryDepthDistillationRunnerCfg):
    """Distill from both student and teacher rollout episodes."""

    @configclass
    class MixedAlgorithmCfg(RslRlDistillationAlgorithmCfg):
        class_name: str = (
            "isaaclab_tasks.contrib.nist.config.agents.mixed_rollout_distillation:MixedRolloutDistillation"
        )
        teacher_rollout_prob: float = 0.5
        recovery_student_steps: int = 8
        """Student segment length for the experimental RecoveryDistillation algorithm."""
        recovery_teacher_steps: int = 0
        """Teacher recovery length; zero preserves whole-episode mixing."""
        replay_fraction: float = 0.0
        """Fraction of existing minibatch samples replaced by balanced replay."""
        replay_capacity_per_stratum: int = 128
        """Maximum retained observations per controller/reset-cell/stage group."""
        replay_insert_per_rollout: int = 256
        """Approximate maximum new replay observations per rollout."""
        teacher_rollout_prob_final: float | None = None
        """Optional final episode probability; None keeps a constant mixture."""
        teacher_rollout_decay_start: int = 5000
        """Completed updates before the cosine decay starts."""
        teacher_rollout_decay_end: int = 35000
        """Completed schedule updates at which the final probability is reached."""

    algorithm: MixedAlgorithmCfg = MixedAlgorithmCfg(num_learning_epochs=2, learning_rate=1.0e-4, gradient_length=8)
