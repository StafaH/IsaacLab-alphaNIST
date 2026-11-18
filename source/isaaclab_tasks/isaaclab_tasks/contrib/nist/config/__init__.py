# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static and reset-selectable Factory task registrations.

The task ships one robot, so the robot-specific fields bind the ``default`` of
each robot preset and need no selector. The static task selects one assembly
through the preset system -- e.g.::

    uv run isaaclab train --task IsaacContrib-Factory-Franka \
        presets=peg_insert_4mm physics=newton_mjwarp

The variant task samples the original 20 NIST pairs at reset. Eleven IndustReal
pairs are available by name but are opt-in.
Restrict training/evaluation to a subset of assemblies with a Hydra override on the
``assembly_variants`` event term, e.g.::

    uv run isaaclab train --task IsaacContrib-Factory-Variant-Franka \
        "env.events.assembly_variants.params.variant_names=['rod_insert_12mm','nut_thread_m12']"

For all-IndustReal training, select ``['industreal']``. Select one or more
``industreal_*`` names for a subset. A list containing both IndustReal and NIST
names trains on a mixture. Place the USDs in
``source/isaaclab_assets/data/Factory/industreal_ige`` or point
``ISAACLAB_INDUSTREAL_ASSET_DIR`` to their directory before launching the scene.

The two-wrist and three-camera depth variant tasks support direct PPO training
with spatial-softmax encoders and a privileged critic. The depth insertion tasks
sample only ``grasped_near_goal`` starts. Use
``IsaacContrib-Factory-Variant-Depth-Insertion-Franka`` for two wrist cameras or
``IsaacContrib-Factory-Variant-Depth-ThirdPerson-Insertion-Franka`` to add the
provisional external camera. The two-wrist task also offers
``rsl_rl_mixed_distillation_cfg_entry_point`` for teacher-driven rollout episodes.
Use ``IsaacContrib-Factory-Variant-Depth-ThirdPerson-Reach-Insertion-Franka`` to
combine ``start_pick``, ``start_random``, and ``grasped_near_goal`` starts.
``IsaacContrib-Factory-Variant-Depth-ThreePhase-Franka`` samples
``grasped_near_goal``, ``start_near_assembled``, and ``start_assembled``.
Use the ``Depth-Reach`` tasks to distill pickup and random starts with equal
sampling across both reset modes and the four 12/16 mm rod and peg variants.
Use ``IsaacContrib-Factory-Variant-Depth-Uniform-Franka`` for uniform sampling
across the full two-camera reset bank.

See :mod:`..factory_presets` for the robot registry and how to add new robots.
"""

import gymnasium as gym

from . import agents

# Imported for its side effect: the module sets each robot-specific field on the
# ``..factory_presets`` classes at import time, and the robot cannot resolve until it has
# run. Keeping it here rather than in ``factory_presets`` leaves that module free of any
# reference to a particular robot.
from . import franka_factory_cfg as _franka_factory_cfg  # noqa: F401

gym.register(
    id="IsaacContrib-Factory-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_env_cfg:FactoryBaseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Factory-Video-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_video_env_cfg:FactoryVideoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_variant_env_cfg:FactoryVariantEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryVariantPPORunnerCfg",
    },
)

for _suffix, _environment, _runner in (
    ("Symmetry", "FactorySymmetryEnvCfg", "FactorySymmetryPPORunnerCfg"),
    ("Symmetry-Baseline", "FactorySymmetryBaselineEnvCfg", "FactoryVariantPPORunnerCfg"),
):
    gym.register(
        id=f"IsaacContrib-Factory-Variant-{_suffix}-Franka",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"isaaclab_tasks.contrib.nist.factory_symmetry_env_cfg:{_environment}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_runner}",
        },
    )

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_depth_ppo_cfg:FactoryDepthPPORunnerCfg",
        "rsl_rl_shared_decoder_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_shared_decoder_cfg:FactorySharedDecoderPPORunnerCfg"
        ),
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthDistillationRunnerCfg"
        ),
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-Uniform-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthUniformEnvCfg",
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthDistillationRunnerCfg"
        ),
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-ThirdPerson-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthThirdPersonEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_depth_ppo_cfg:FactoryDepthThirdPersonPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthThirdPersonDistillationRunnerCfg"
        ),
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-Insertion-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthInsertionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_depth_ppo_cfg:FactoryDepthPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthDistillationRunnerCfg"
        ),
        "rsl_rl_mixed_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthMixedDistillationRunnerCfg"
        ),
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-ThreePhase-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthThreePhaseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_depth_ppo_cfg:FactoryDepthPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-Reach-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_depth_ppo_cfg:FactoryDepthPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthDistillationRunnerCfg"
        ),
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-ThirdPerson-Reach-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ("isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthThirdPersonReachEnvCfg"),
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthThirdPersonDistillationRunnerCfg"
        ),
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-ThirdPerson-Insertion-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthThirdPersonInsertionEnvCfg"
        ),
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthThirdPersonDistillationRunnerCfg"
        ),
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-ThirdPerson-Reach-Insertion-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.contrib.nist.factory_depth_env_cfg:FactoryDepthThirdPersonReachInsertionEnvCfg"
        ),
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthThirdPersonDistillationRunnerCfg"
        ),
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Video-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_video_env_cfg:FactoryVariantVideoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryVariantPPORunnerCfg",
    },
)

# Controlled Factory distillation continuation experiments.
for _suffix, _environment, _runner in (
    (
        "ThirdPerson-Reach-Insertion-Mixture",
        "FactoryDepthReachInsertionMixtureEnvCfg",
        "FactoryDepthThirdPersonDistillationRunnerCfg",
    ),
    (
        "ThirdPerson-Reach-Grasp-Insertion-Mixture",
        "FactoryDepthReachGraspInsertionMixtureEnvCfg",
        "FactoryDepthThirdPersonDistillationRunnerCfg",
    ),
    ("FourCamera-Reach", "FactoryDepthFourCameraReachEnvCfg", "FactoryDepthFourCameraDistillationRunnerCfg"),
    (
        "FourCamera-Reach-Insertion-Mixture",
        "FactoryDepthFourCameraReachInsertionMixtureEnvCfg",
        "FactoryDepthFourCameraDistillationRunnerCfg",
    ),
):
    _experiment_module = "isaaclab_tasks.contrib.nist.factory_depth_experiments_cfg"
    gym.register(
        id=f"IsaacContrib-Factory-Variant-Depth-{_suffix}-Franka",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_experiment_module}:{_environment}",
            "rsl_rl_distillation_cfg_entry_point": f"{_experiment_module}:{_runner}",
        },
    )

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-Wrist-Reach-Insertion-Mixture-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.contrib.nist.factory_depth_experiments_cfg:FactoryDepthWristReachInsertionMixtureEnvCfg"
        ),
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_depth_distillation_cfg:FactoryDepthMixedDistillationRunnerCfg"
        ),
    },
)

for _suffix, _mixed_runner in (
    ("ThirdPerson-Reach", "FactoryDepthThirdPersonMixedDistillationRunnerCfg"),
    ("ThirdPerson-Reach-Insertion-Mixture", "FactoryDepthThirdPersonMixedDistillationRunnerCfg"),
    ("ThirdPerson-Reach-Grasp-Insertion-Mixture", "FactoryDepthThirdPersonMixedDistillationRunnerCfg"),
    ("FourCamera-Reach-Insertion-Mixture", "FactoryDepthFourCameraMixedDistillationRunnerCfg"),
):
    gym.spec(f"IsaacContrib-Factory-Variant-Depth-{_suffix}-Franka").kwargs[
        "rsl_rl_mixed_distillation_cfg_entry_point"
    ] = f"isaaclab_tasks.contrib.nist.factory_depth_experiments_cfg:{_mixed_runner}"


gym.register(
    id="IsaacContrib-Reach-Franka-NIST",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.reach_env_cfg:NistReachEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.contrib.nist.config.agents.rsl_rl_reach_cfg:NistReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


for _suffix in ("Symmetry", "Decision"):
    gym.register(
        id=f"IsaacContrib-Factory-Shared-{_suffix}-Franka",
        entry_point="isaaclab_tasks.contrib.nist.factory_shared_env:FactorySharedEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"isaaclab_tasks.contrib.nist.factory_shared_env_cfg:FactoryShared{_suffix}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_shared_decoder_cfg:FactoryShared{_suffix}PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )


gym.register(
    id="IsaacContrib-Factory-Shared-FourAsset-Beta-Franka",
    entry_point="isaaclab_tasks.contrib.nist.factory_shared_env:FactorySharedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_shared_env_cfg:FactorySharedFourAssetBetaEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_shared_decoder_cfg:FactorySharedFourAssetBetaPPORunnerCfg",
        "default_agent": "rsl_rl",
        "agent_preset_compatibility": {"rsl_rl_cfg_entry_point": ("early_handoff", "supervision_floor")},
    },
)


for _suffix in ("Beta", "Heteroscedastic"):
    gym.register(
        id=f"IsaacContrib-Factory-State-{_suffix}-Franka",
        entry_point="isaaclab_tasks.contrib.nist.factory_shared_env:FactorySharedEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"isaaclab_tasks.contrib.nist.factory_state_env_cfg:FactoryState{_suffix}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_state_decision_cfg:FactoryState{_suffix}PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
