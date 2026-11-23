# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared-decoder model configuration, independent of the training algorithm."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from .models import SimBaModelCfg
from .rsl_rl_visual_cfg import DepthActorCfg
from .rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg


@configclass
class SharedDecoderActorCfg:
    """Two wrist-depth encoders and a privileged encoder sharing one action decoder."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models:SharedDecoderActor"
    visual_model_cfg: SimBaModelCfg = DepthActorCfg()
    state_model_cfg: SimBaModelCfg = FactoryVariantPPORunnerCfg().actor
    distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar")
    latent_dim: int = 64
    hidden_dim: int = 256
    num_blocks: int = 2
    expansion_factor: int = 4
    activation: str = "swish"


@configclass
class SharedDecoderCriticCfg(SimBaModelCfg):
    """Privileged SimBa critic with one value head per behavior branch."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models:SharedDecoderCritic"
    hidden_dim: int = 256
    activation: str = "swish"
    obs_normalization: bool = True
    encoder_cfg = FactoryVariantPPORunnerCfg().critic.encoder_cfg
