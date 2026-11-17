# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AlphaNIST assembly with recurrent vision and grasp-gated learned gaze."""

import gymnasium as gym

gym.register(
    id="IsaacEye-AlphaNIST-StateTeacher-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.state:FactoryStateTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.state:FactoryStateTeacherPPORunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": f"{__name__}.state:FactoryStateTeacherPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

for _name in ("Scene", "WristScene"):
    gym.register(
        id=f"IsaacEye-AlphaNIST-Uniform{_name}-Franka",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uniform:FactoryUniform{_name}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:FactoryUniform{_name}PPORunnerCfg",
            "rsl_rl_ppo_cfg_entry_point": f"{__name__}.agents:FactoryUniform{_name}PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

gym.register(
    id="IsaacEye-AlphaNIST-Foveated-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config:FactoryFoveatedOracleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:FactoryFoveatedOraclePPORunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": f"{__name__}.agents:FactoryFoveatedOraclePPORunnerCfg",
        "rsl_rl_dagger_cfg_entry_point": f"{__name__}.agents:FactoryFoveatedOracleDaggerRunnerCfg",
        "default_agent": "rsl_rl",
    },
)

# Keep the historical hard-coded fixation recipe explicit, for old checkpoints.
gym.register(
    id="IsaacEye-AlphaNIST-FixedGaze-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config:FactoryFoveatedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:FactoryFoveatedDaggerRunnerCfg",
        "default_agent": "rsl_rl",
    },
)
