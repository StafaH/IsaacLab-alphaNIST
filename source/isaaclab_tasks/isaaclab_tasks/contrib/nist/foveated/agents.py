# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Online DAgger and teacher-free PPO with the same recurrent visual actor."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
)

from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg


@configclass
class FoveatedRecurrentModelCfg:
    class_name: str = "isaaclab_tasks.contrib.nist.foveated.models:FoveatedRecurrentModel"
    fusion_dim: int = 128
    fusion_width: int = 256
    fusion_heads: int = 4
    fusion_blocks: int = 2
    spatial_channels: int = 4
    rnn_type: str = "gru"
    rnn_hidden_dim: int = 256
    rnn_num_layers: int = 1
    simba_blocks: int = 2
    expansion_factor: int = 4
    obs_normalization: bool = True
    use_mixed_precision: bool = False
    distribution_cfg: RslRlMLPModelCfg.GaussianDistributionCfg | None = None


@configclass
class FactoryFoveatedDaggerRunnerCfg(RslRlDistillationRunnerCfg):
    logger = "wandb"
    wandb_project = "fovi-alpha-nist"
    num_steps_per_env = 1
    max_iterations = 15000
    save_interval = 100
    experiment_name = "nist_foveated_dagger"
    obs_groups = {"student": ["proprio", "vision"], "teacher": ["policy", "perception"]}
    student = FoveatedRecurrentModelCfg(use_mixed_precision=True)
    teacher = FactoryVariantPPORunnerCfg().actor
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=1,
        gradient_length=1,
        learning_rate=1e-4,
        max_grad_norm=1.0,
        loss_type="mse",
    )

    def __post_init__(self) -> None:
        # Upstream distillation updates on complete TBPTT blocks only.
        if self.num_steps_per_env % self.algorithm.gradient_length:
            raise ValueError("DAgger rollout length must be divisible by gradient_length.")


@configclass
class FactoryFoveatedPPORunnerCfg(FactoryVariantPPORunnerCfg):
    logger = "wandb"
    wandb_project = "fovi-alpha-nist"
    experiment_name = "nist_foveated_ppo"
    obs_groups = {"actor": ["proprio", "vision"], "critic": ["policy", "perception"]}
    actor = FoveatedRecurrentModelCfg(
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3, std_type="scalar")
    )


@configclass
class NistOraclePpoAlgorithmCfg:
    """Resolved Alpha NIST PPO settings with gaze-only supervision."""

    class_name: str = "isaaclab_tasks.contrib.nist.foveated.ppo:NistOraclePPO"
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 6e-3
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-4
    schedule: str = "fixed"
    gamma: float = 0.995
    lam: float = 0.90
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    rnd_cfg: dict | None = None
    symmetry_cfg: dict | None = None
    oracle_weight: float = 1.0
    oracle_std: float = 1e-4


@configclass
class FactoryFoveatedOraclePPORunnerCfg(FactoryFoveatedPPORunnerCfg):
    experiment_name = "nist_foveated_oracle_ppo"
    algorithm = NistOraclePpoAlgorithmCfg()
    actor = FoveatedRecurrentModelCfg(
        use_mixed_precision=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3, std_type="scalar"),
    )


@configclass
class FactoryUniformScenePPORunnerCfg(FactoryFoveatedOraclePPORunnerCfg):
    """Match the recurrent PPO optimizer while removing camera actions and supervision."""

    experiment_name = "nist_uniform_scene_ppo"
    algorithm = NistOraclePpoAlgorithmCfg(
        class_name="isaaclab_tasks.contrib.nist.foveated.ppo:NistVisualPPO", oracle_weight=0.0
    )


@configclass
class FactoryUniformWristScenePPORunnerCfg(FactoryUniformScenePPORunnerCfg):
    experiment_name = "nist_uniform_wrist_scene_ppo"


@configclass
class NistOracleDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = "isaaclab_tasks.contrib.nist.foveated.distillation:NistOracleDistillation"
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    gradient_length: int = 32
    learning_rate: float = 1e-4
    max_grad_norm: float = 1.0
    loss_type: str = "mse"
    oracle_weight: float = 1.0
    oracle_std: float = 1e-4


@configclass
class FactoryFoveatedOracleDaggerRunnerCfg(FactoryFoveatedDaggerRunnerCfg):
    """Match PPO's camera, recurrent window and optimizer reuse for motor imitation."""

    experiment_name = "nist_foveated_oracle_dagger"
    num_steps_per_env = 32
    max_iterations = 15000
    init_at_random_ep_len = True
    student = FactoryFoveatedOraclePPORunnerCfg().actor
    algorithm = NistOracleDistillationAlgorithmCfg()
