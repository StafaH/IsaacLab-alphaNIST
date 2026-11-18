# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in concurrent state/vision PPO for the existing two-wrist Factory task."""

import copy

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg

from isaaclab_tasks.utils import PresetCfg

from .models import SimBaModelCfg
from .rsl_rl_depth_distillation_cfg import _student_model
from .rsl_rl_depth_ppo_cfg import FactoryDepthPPORunnerCfg
from .rsl_rl_ppo_cfg import _FACTORY_PPO_KWARGS, FactoryVariantPPORunnerCfg


@configclass
class SharedDecoderActorCfg:
    """Modality encoders, common bottleneck, and shared action decoder."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models:SharedDecoderActor"
    visual_model_cfg: SimBaModelCfg = _student_model(init_std=0.3)
    state_model_cfg: SimBaModelCfg = copy.deepcopy(FactoryVariantPPORunnerCfg().actor)
    distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3, std_type="scalar")
    latent_dim: int = 64
    hidden_dim: int = 256
    num_blocks: int = 2
    expansion_factor: int = 4
    activation: str = "swish"


@configclass
class SharedDecoderPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Concurrent PPO with optional alignment and a visual-only final phase."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.shared_decoder_ppo:SharedDecoderPPO"
    state_rollout_prob: float = 0.5
    state_rollout_prob_final: float = 0.0
    schedule_start: int = 5000
    schedule_end: int = 35000
    alignment_coef: float = 0.1
    alignment_decay: bool = True
    state_rollout_prob_floor: float | None = None


@configclass
class FactorySharedDecoderPPORunnerCfg(FactoryDepthPPORunnerCfg):
    """Train both Factory observation paths from scratch with a shared decoder."""

    experiment_name = "factory_shared_decoder_ppo"
    obs_groups = {
        "actor": ["proprio", "wrist_depth_1", "wrist_depth_2"],
        "state_actor": ["policy", "perception"],
        "critic": ["policy", "perception", "proprio"],
    }
    actor: SharedDecoderActorCfg = SharedDecoderActorCfg()
    critic: SimBaModelCfg = copy.deepcopy(FactoryVariantPPORunnerCfg().critic)
    algorithm: SharedDecoderPpoAlgorithmCfg = SharedDecoderPpoAlgorithmCfg(**_FACTORY_PPO_KWARGS)

    def __post_init__(self) -> None:
        self.critic.class_name = "isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models:SharedDecoderCritic"
        for encoder in self.actor.visual_model_cfg.encoder_cfg.values():
            encoder.pooling = "spatial_softmax"


@configclass
class FactorySharedSymmetryPPORunnerCfg(FactorySharedDecoderPPORunnerCfg):
    """October full-NIST recipe with eager set encoders and decaying guidance."""

    experiment_name = "factory_shared_symmetry_ppo"
    max_iterations = 50000
    save_interval = 500
    seed = 42
    obs_groups = {
        "actor": ["proprio", "wrist_depth_1", "wrist_depth_2"],
        "state_actor": ["policy", "perception", "alignment"],
        "critic": ["policy", "perception", "alignment", "proprio"],
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.num_mini_batches = 16
        for model in (self.actor.state_model_cfg, self.critic):
            model.encoder_cfg = {
                "perception": SimBaModelCfg.PointSetEncoderCfg(point_counts=(256, 1920, 256)),
                "alignment": SimBaModelCfg.SymmetryPoseEncoderCfg(),
            }


@configclass
class FactoryDecisionDistributionCfg:
    """Seven state-dependent arm deviations and one learned gripper deviation."""

    class_name: str = (
        "isaaclab_tasks.contrib.nist.config.agents.decision_policy:FactoryDecisionHeteroscedasticDistribution"
    )
    init_std: float = 1.0
    std_range: tuple[float, float] = (0.05, 2.0)


@configclass
class FactorySharedDecisionPPORunnerCfg(FactorySharedDecoderPPORunnerCfg):
    """November full-NIST behavior, trained from scratch with a retained guidance floor."""

    experiment_name = "factory_shared_decision_ppo"
    max_iterations = 100000
    save_interval = 500
    seed = 42

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actor.class_name = "isaaclab_tasks.contrib.nist.config.agents.decision_policy:FactoryDecisionActor"
        self.actor.distribution_cfg = FactoryDecisionDistributionCfg()
        self.algorithm.num_mini_batches = 16
        self.algorithm.alignment_decay = False
        self.algorithm.state_rollout_prob_floor = 0.1


@configclass
class FactoryDecisionBetaDistributionCfg(FactoryDecisionDistributionCfg):
    """Bounded Beta arm exploration with the same decision-aware Gaussian gripper."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.decision_policy:FactoryDecisionBetaDistribution"


@configclass
class FactoryFourAssetGuidanceCfg(PresetCfg):
    """Two original cosine schedules; neither clamps the curve with a probability floor."""

    early_handoff = SharedDecoderPpoAlgorithmCfg(
        **{**_FACTORY_PPO_KWARGS, "num_mini_batches": 16},
        alignment_coef=0.1,
        alignment_decay=False,
        schedule_start=5000,
        schedule_end=15000,
        state_rollout_prob=0.5,
        state_rollout_prob_final=0.0,
        state_rollout_prob_floor=None,
    )
    supervision_floor = SharedDecoderPpoAlgorithmCfg(
        **{**_FACTORY_PPO_KWARGS, "num_mini_batches": 16},
        alignment_coef=0.1,
        alignment_decay=False,
        schedule_start=5000,
        schedule_end=35000,
        state_rollout_prob=0.5,
        state_rollout_prob_final=0.1,
        state_rollout_prob_floor=None,
    )
    default = supervision_floor


@configclass
class FactorySharedFourAssetBetaPPORunnerCfg(FactorySharedDecoderPPORunnerCfg):
    """Four-asset Beta PPO with selectable early-handoff and supervision-floor experiments."""

    experiment_name = "factory_shared_four_asset_beta_ppo"
    max_iterations = 50000
    save_interval = 500
    seed = 42
    algorithm: FactoryFourAssetGuidanceCfg = FactoryFourAssetGuidanceCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actor.class_name = "isaaclab_tasks.contrib.nist.config.agents.decision_policy:FactoryDecisionActor"
        self.actor.distribution_cfg = FactoryDecisionBetaDistributionCfg()
