# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST assembly with a Franka, written with MDP2: the counterpart of ``IsaacContrib-Factory-Variant-Franka``."""

import gymnasium as gym

gym.register(
    id="Isaac-Factory-Variant-Franka-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nist_env_cfg:NistEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg:FactoryVariantPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
