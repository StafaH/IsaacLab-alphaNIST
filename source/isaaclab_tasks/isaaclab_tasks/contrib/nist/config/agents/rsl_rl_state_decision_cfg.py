# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State-only PPO configurations for the November 1 full-NIST distribution studies."""

from isaaclab.utils.configclass import configclass

from .rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg
from .rsl_rl_shared_decoder_cfg import FactoryDecisionBetaDistributionCfg, FactoryDecisionDistributionCfg


@configclass
class FactoryStateBetaPPORunnerCfg(FactoryVariantPPORunnerCfg):
    """Bounded Beta state policy with the historical full-NIST PPO settings."""

    experiment_name = "factory_fullnist_state_ppo"
    max_iterations = 50000
    save_interval = 500
    seed = 42
    clip_actions = None

    def __post_init__(self) -> None:
        self.actor.class_name = "isaaclab_tasks.contrib.nist.config.agents.decision_policy:FactoryStateDecisionActor"
        self.actor.distribution_cfg = FactoryDecisionBetaDistributionCfg()
        for model in (self.actor, self.critic):
            model.encoder_normalization = False


@configclass
class FactoryStateHeteroscedasticPPORunnerCfg(FactoryStateBetaPPORunnerCfg):
    """State-dependent Gaussian arm with the same controller-aware gripper and PPO."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actor.distribution_cfg = FactoryDecisionDistributionCfg()
