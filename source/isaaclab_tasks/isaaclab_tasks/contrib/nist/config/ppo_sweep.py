# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional task registrations for the AlphaNIST PPO ablations."""

from itertools import product

import gymnasium as gym
import warp as wp

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_depth_cfg import FactoryDepthPPORunnerCfg
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_shared_decoder_cfg import FactorySharedDecoderPPORunnerCfg
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_visual_cfg import FactoryFoveatedOraclePPORunnerCfg
from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import FactoryFoveatedOracleEnvCfg
from isaaclab_tasks.contrib.nist.config.franka_factory_cfg import FRANKA_ARM_LIMITS, RobotActionsCfg
from isaaclab_tasks.contrib.nist.factory_controller_aware_env_cfg import (
    FactoryControllerAwareEnvCfg,
    FactoryControllerAwareObservationsCfg,
    FactoryControllerAwareRewardsCfg,
)
from isaaclab_tasks.contrib.nist.factory_depth_env_cfg import FactoryDepthEnvCfg, FactorySharedDecoderEnvCfg
from isaaclab_tasks.contrib.nist.factory_variant_env_cfg import FactoryVariantEnvCfg
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import AssemblyVariantContext


class CanonicalVariantContext(AssemblyVariantContext):
    """Use the first authored keypoint for insertion, grasping, and reset generation."""

    def _prepare_symmetry(self, device: str) -> None:
        super()._prepare_symmetry(device)
        assembled, tip, candidates, counts, axes, modes = self.insertion_geometry
        # Formerly symmetric parts compare the full rotation to the single authored insertion pose.
        canonical_modes = wp.from_torch((wp.to_torch(modes) > 0).int(), dtype=wp.int32)
        counts = wp.array([1] * len(counts), dtype=wp.int32, device=device)
        self.insertion_geometry = assembled, tip, candidates, counts, axes, canonical_modes
        for name, (poses, sizes) in self._keypoint_tables.items():
            self._keypoint_tables[name] = poses[:, :1], sizes.new_ones(sizes.shape)


def _canonical_env() -> FactoryVariantEnvCfg:
    cfg = FactoryVariantEnvCfg()
    cfg.events.assembly_variants.func = CanonicalVariantContext
    return cfg


def _environment(mode: str, controller: bool, clip: bool) -> FactoryVariantEnvCfg:
    if mode in ("Foveated", "Depth", "StateGuidedDepth"):
        cfg = {
            "Foveated": FactoryFoveatedOracleEnvCfg,
            "Depth": FactoryDepthEnvCfg,
            "StateGuidedDepth": FactorySharedDecoderEnvCfg,
        }[mode]()
        if mode != "Foveated":
            cfg.actions = RobotActionsCfg().default.copy()
        if controller:
            cfg.actions.gripper_action = RobotActionsCfg().rate_limited_gripper.gripper_action
            control_obs = FactoryControllerAwareObservationsCfg().policy
            for group in (cfg.observations.policy, cfg.observations.proprio):
                group.joint_velocity_ratio = control_obs.joint_velocity_ratio.copy()
                group.gripper_controller = control_obs.gripper_controller.copy()
                if clip:
                    group.prev_action.clip = control_obs.prev_action.clip

            control_rewards = FactoryControllerAwareRewardsCfg()
            cfg.rewards.action_l2 = control_rewards.action_l2
            cfg.rewards.action_rate_l2 = control_rewards.action_rate_l2
            cfg.rewards.gripper_switch = control_rewards.gripper_switch
        cfg.actions.arm_action.clip = FRANKA_ARM_LIMITS.copy() if clip else None
        if mode == "Foveated":
            cfg.observations.vision.tokens.params["reference"] = "/opt/alphanist-runtime/dino"
        return cfg

    if controller:
        cfg = FactoryControllerAwareEnvCfg()
        if not clip:
            cfg.actions.arm_action.clip = None
            cfg.observations.policy.prev_action.clip = None
        return cfg

    cfg = FactoryVariantEnvCfg()
    if clip:
        cfg.actions.default.arm_action.clip = FRANKA_ARM_LIMITS.copy()
    return cfg


def _agent(mode: str, state_std: bool) -> FactoryVariantPPORunnerCfg:
    cfg = {
        "State": FactoryVariantPPORunnerCfg,
        "Foveated": FactoryFoveatedOraclePPORunnerCfg,
        "Depth": FactoryDepthPPORunnerCfg,
        "StateGuidedDepth": FactorySharedDecoderPPORunnerCfg,
    }[mode]()
    if state_std:
        distribution = cfg.actor.distribution_cfg
        # Predict bounded log-std, as in the decision-aware policy. Direct std can
        # cross zero in one update; its 1e-6 floor makes PPO likelihoods overflow.
        cfg.actor.distribution_cfg = RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(
            init_std=distribution.init_std, std_type="log", std_range=(0.05, 2.0)
        )
    return cfg


def register() -> None:
    """Register the ablations without changing the standard Factory tasks."""
    cases = [("Canonical", _canonical_env, FactoryVariantPPORunnerCfg)]
    for mode, controller, clip, state_std in product(
        ("State", "Foveated", "Depth", "StateGuidedDepth"), (False, True), (False, True), (False, True)
    ):
        name = f"{mode}-C{int(controller)}-A{int(clip)}-S{int(state_std)}"
        cases.append(
            (
                name,
                lambda flags=(mode, controller, clip): _environment(*flags),
                lambda flags=(mode, state_std): _agent(*flags),
            )
        )

    for name, environment, agent in cases:
        gym.register(
            id=f"IsaacContrib-Factory-Sweep-{name}-Franka",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": environment, "rsl_rl_cfg_entry_point": agent, "default_agent": "rsl_rl"},
        )
