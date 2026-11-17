# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged AlphaNIST teacher in the same compact scene as visual policies."""

from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg

from .config import FactoryFoveatedEnvCfg, FactoryVariantObservationsCfg


@configclass
class FactoryStateTeacherEnvCfg(FactoryFoveatedEnvCfg):
    observations: FactoryVariantObservationsCfg = FactoryVariantObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.eye = None
        self.num_rerenders_on_reset = 0


@configclass
class FactoryStateTeacherPPORunnerCfg(FactoryVariantPPORunnerCfg):
    """Original SimBa/state-history PPO recipe, with experiment logging."""

    logger = "wandb"
    wandb_project = "fovi-alpha-nist"
    experiment_name = "nist_state_teacher_ppo"
    save_interval = 100
