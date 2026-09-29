# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct PPO training for the Factory wrist-depth policy."""

from isaaclab.utils.configclass import configclass

from .models import SimBaModelCfg
from .rsl_rl_depth_distillation_cfg import _student_model
from .rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg


@configclass
class FactoryDepthPPORunnerCfg(FactoryVariantPPORunnerCfg):
    """Train the two-camera actor with a privileged critic and the variant PPO settings."""

    experiment_name = "factory_depth_ppo"
    obs_groups = {
        "actor": ["proprio", "wrist_depth_1", "wrist_depth_2"],
        "critic": ["policy", "perception"],
    }
    actor: SimBaModelCfg = _student_model(init_std=1.0)


@configclass
class FactoryDepthThirdPersonPPORunnerCfg(FactoryDepthPPORunnerCfg):
    """Train the three-camera actor with the same privileged critic and PPO settings."""

    experiment_name = "factory_depth_third_person_ppo"
    obs_groups = {
        "actor": ["proprio", "wrist_depth_1", "wrist_depth_2", "third_person_depth"],
        "critic": ["policy", "perception"],
    }
    actor: SimBaModelCfg = _student_model(include_third_person=True, init_std=1.0)
