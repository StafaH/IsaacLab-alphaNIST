# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Minimal concurrent state/visual PPO recipe for the two-wrist Factory task."""

from isaaclab.utils import configclass

from .rsl_rl_depth_cfg import FactoryDepthPPORunnerCfg
from .rsl_rl_ppo_cfg import FactoryPpoAlgorithmCfg
from .shared_decoder_cfg import SharedDecoderActorCfg, SharedDecoderCriticCfg


@configclass
class SharedDecoderPpoAlgorithmCfg(FactoryPpoAlgorithmCfg):
    """On-policy episode mixing with a cosine state-guidance schedule."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.shared_decoder_ppo:SharedDecoderPPO"
    state_rollout_prob: float = 0.5
    state_rollout_prob_final: float = 0.0
    schedule_start: int = 5000
    schedule_end: int = 35000
    alignment_coef: float = 0.1
    alignment_decay: bool = False
    state_rollout_prob_floor: float | None = None
    normalize_advantage_per_mini_batch: bool = False
    debug_numerics_dir: str | None = None


@configclass
class FactorySharedDecoderPPORunnerCfg(FactoryDepthPPORunnerCfg):
    """Train both branches from scratch while preserving the vanilla task behavior."""

    experiment_name = "factory_shared_decoder_ppo"
    max_iterations = 50000
    save_interval = 500
    seed = 42
    obs_groups = {
        "actor": ["proprio", "wrist_depth_1", "wrist_depth_2"],
        "state_actor": ["policy", "perception"],
        "critic": ["policy", "perception", "proprio"],
    }
    actor: SharedDecoderActorCfg = SharedDecoderActorCfg()
    critic: SharedDecoderCriticCfg = SharedDecoderCriticCfg()
    algorithm: SharedDecoderPpoAlgorithmCfg = SharedDecoderPpoAlgorithmCfg()
