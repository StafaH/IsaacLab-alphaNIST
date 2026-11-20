# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct visual PPO and reusable depth-actor configuration."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from .models import SimBaModelCfg
from .rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg


@configclass
class DepthEncoderCfg(SimBaModelCfg.EncoderCfg):
    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.depth_models:DepthEncoder"
    output_dim: int = 128


@configclass
class DepthActorCfg(SimBaModelCfg):
    """Deployment inputs only: proprioception and two single-channel wrist images."""

    hidden_dim: int = 256
    activation: str = "swish"
    obs_normalization: bool = True
    encoder_cfg = {"wrist_depth_1": DepthEncoderCfg(), "wrist_depth_2": DepthEncoderCfg()}
    distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar")


@configclass
class FactoryDepthPPORunnerCfg(FactoryVariantPPORunnerCfg):
    """Train the depth actor with vanilla variant PPO and a privileged critic."""

    experiment_name = "factory_depth_ppo"
    obs_groups = {"actor": ["proprio", "wrist_depth_1", "wrist_depth_2"], "critic": ["policy", "perception"]}
    actor: DepthActorCfg = DepthActorCfg()
