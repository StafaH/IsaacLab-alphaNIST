# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State-only decision-aware PPO recipe, independent of visual policy modules."""

from isaaclab.utils import configclass

from .rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg


@configclass
class FactoryStateGaussianCfg:
    """State-dependent Gaussian arm exploration and a controller-aware Gaussian gripper."""

    class_name: str = (
        "isaaclab_tasks.contrib.nist.config.agents.state_policy:FactoryDecisionHeteroscedasticDistribution"
    )
    init_std: float = 1.0
    std_range: tuple[float, float] = (0.05, 2.0)


@configclass
class FactoryStatePPORunnerCfg(FactoryVariantPPORunnerCfg):
    """Train a fresh camera-free policy with the reference PPO/control hyperparameters."""

    experiment_name = "factory_state_decision_ppo"
    max_iterations = 50000
    save_interval = 500
    seed = 42
    clip_actions = None
    actor = FactoryVariantPPORunnerCfg().actor.replace(
        class_name="isaaclab_tasks.contrib.nist.config.agents.state_policy:FactoryStateDecisionActor",
        distribution_cfg=FactoryStateGaussianCfg(),
    )
