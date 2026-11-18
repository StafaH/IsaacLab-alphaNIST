# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO baselines for NIST deployment reaching."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from isaaclab_tasks.utils import PresetCfg

from .models import SimBaModelCfg
from .rsl_rl_ppo_cfg import _FACTORY_PPO_KWARGS


@configclass
class ReachBetaDistributionCfg(RslRlMLPModelCfg.DistributionCfg):
    """Bounded seven-joint Beta policy distribution."""

    class_name: str = "BetaDistribution"
    action_range: tuple[float, float] = (-1.0, 1.0)


@configclass
class ReachActorCfg(PresetCfg):
    """Keep observations and action decoding fixed across backbone/head comparisons."""

    mlp_hetero = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(init_std=0.5, std_type="log"),
    )
    mlp_gaussian = mlp_hetero.replace(
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5, std_type="log")
    )
    mlp_beta = mlp_hetero.replace(distribution_cfg=ReachBetaDistributionCfg())
    simba_hetero = SimBaModelCfg(
        hidden_dim=256,
        num_blocks=2,
        expansion_factor=4,
        activation="swish",
        obs_normalization=True,
        encoder_cfg=None,
        distribution_cfg=mlp_hetero.distribution_cfg,
    )
    simba_beta = simba_hetero.replace(distribution_cfg=ReachBetaDistributionCfg())
    default = mlp_hetero


@configclass
class ReachCriticCfg(PresetCfg):
    """Match the critic backbone to the selected actor backbone."""

    mlp_hetero = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    mlp_gaussian = mlp_hetero
    mlp_beta = mlp_hetero
    simba_hetero = SimBaModelCfg(
        hidden_dim=256,
        num_blocks=2,
        expansion_factor=4,
        activation="swish",
        obs_normalization=True,
        encoder_cfg=None,
    )
    simba_beta = simba_hetero
    default = mlp_hetero


@configclass
class ReachObservationSetsCfg(PresetCfg):
    """Select the optional privileged critic without adding actor inputs."""

    privileged_critic = {"actor": ["policy"], "critic": ["training_state"]}
    default = {"actor": ["policy"], "critic": ["policy"]}


@configclass
class NistReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Reference-style MLP heteroscedastic PPO with NIST optimizer defaults."""

    num_steps_per_env = 32
    max_iterations = 5000
    save_interval = 100
    experiment_name = "nist_reach"
    wandb_project = "franka_dyn_Nov_12"
    obs_groups = ReachObservationSetsCfg()
    clip_actions = 1.0
    actor = ReachActorCfg()
    critic = ReachCriticCfg()
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="isaaclab_tasks.contrib.nist.config.agents.reach_ppo:ReachPPO", **_FACTORY_PPO_KWARGS
    )
