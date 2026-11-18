# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deployment contracts for state-only NIST reaching."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import ObservationTermCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.contrib.nist.reach_mdp import ReachJointHistory, reach_goal_rot_6d
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


@pytest.mark.parametrize("backend", ["newton_mjwarp", "isaacsim_physx"])
def test_nist_reach_deployment_configuration(backend: str) -> None:
    cfg = resolve_presets(
        load_cfg_from_registry("IsaacContrib-Reach-Franka-NIST", "env_cfg_entry_point"), selected=[backend]
    )
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.04)
    assert cfg.episode_length_s == 20.0
    assert cfg.actions.arm_action.hold_target
    assert cfg.actions.arm_action.preserve_order
    assert cfg.observations.policy.joint_history.params == {"history_length": 5, "include_actions": True}
    assert cfg.commands.ee_pose.tcp_rotation == (0.0, -1.0, 0.0, 0.0)
    assert cfg.commands.ee_pose.position_success_threshold == 0.0025
    assert cfg.commands.ee_pose.orientation_success_threshold == pytest.approx(math.radians(1.0))
    assert cfg.commands.ee_pose.linear_speed_threshold == 0.02
    assert cfg.commands.ee_pose.angular_speed_threshold == 0.1
    assert cfg.commands.ee_pose.hold_time == 0.2
    assert not cfg.terminations.success.params["terminate"]
    assert cfg.scene.robot.actuators["panda_arm"].armature["panda_joint[1-2]"] == 0.6057
    if backend == "newton_mjwarp":
        assert cfg.scene.robot.spawn.rigid_props.gravcomp == 1.0
    else:
        assert cfg.scene.robot.spawn.rigid_props.disable_gravity


def test_goal_rotation_uses_reference_row_convention() -> None:
    # A 90-degree base-frame Z rotation has rows [0, -1, 0], [1, 0, 0].
    goal = torch.tensor([[0.4, 0.0, 0.3, 0.0, 0.0, 2**-0.5, 2**-0.5]])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(command=goal)))
    expected = torch.tensor([[0.4, 0.0, 0.3, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0]])
    torch.testing.assert_close(reach_goal_rot_6d(env), expected, atol=1e-6, rtol=0.0)


def test_history_orders_samples_and_resets_only_selected_environments() -> None:
    positions = torch.arange(14, dtype=torch.float32).reshape(2, 7)
    robot = SimpleNamespace(
        data=SimpleNamespace(joint_pos=SimpleNamespace(torch=positions)),
        find_joints=lambda names, preserve_order: (list(range(7)), names),
    )
    env = SimpleNamespace(
        scene={"robot": robot},
        device="cpu",
        num_envs=2,
        common_step_counter=0,
        action_manager=SimpleNamespace(action=torch.zeros(2, 7)),
    )
    env.action_manager.get_term = lambda name: SimpleNamespace(raw_actions=env.action_manager.action)
    cfg = ObservationTermCfg(func=ReachJointHistory, params={"history_length": 5, "include_actions": True})
    history = ReachJointHistory(cfg, env)
    initial = positions.clone()
    first = history(env).clone()
    assert first.shape == (2, 70)
    torch.testing.assert_close(first[:, :35].reshape(2, 5, 7), initial[:, None].expand(-1, 5, -1))
    assert not first[:, 35:].any()

    positions.add_(0.1)
    env.action_manager.action.fill_(0.25)
    env.common_step_counter += 1
    second = history(env).clone()
    torch.testing.assert_close(second[:, :7], positions)
    torch.testing.assert_close(second[:, 7:14], initial)
    torch.testing.assert_close(second[:, 35:42], torch.full((2, 7), 0.25))
    # Re-reading observations must not advance history.
    torch.testing.assert_close(history(env), second)

    positions[0].fill_(0.5)
    history.reset([0])
    after_reset = history(env)
    torch.testing.assert_close(after_reset[0, :35], torch.full((35,), 0.5))
    assert not after_reset[0, 35:].any()
    torch.testing.assert_close(after_reset[1], second[1])


@pytest.mark.parametrize("preset", ["nist_scale", "reference_scale"])
def test_action_scale_presets_preserve_hold_semantics(preset: str) -> None:
    cfg = resolve_presets(
        load_cfg_from_registry("IsaacContrib-Reach-Franka-NIST", "env_cfg_entry_point"), selected=[preset]
    )
    assert cfg.episode_length_s == 20.0
    assert cfg.actions.arm_action.hold_target
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.04)
    if preset == "reference_scale":
        assert cfg.actions.arm_action.scale == 0.02
    else:
        assert cfg.actions.arm_action.scale["panda_joint7"] == 0.2


def test_kl_diagnostic_refreshes_the_distribution_for_its_probe_batch(monkeypatch) -> None:
    """A final PPO minibatch can have a different size than the diagnostic batch."""
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    from isaaclab_tasks.contrib.nist.config.agents.reach_ppo import ReachPPO

    obs = TensorDict({"policy": torch.randn(12, 79)}, batch_size=[12])
    actor = MLPModel(
        obs,
        {"actor": ["policy"]},
        "actor",
        7,
        hidden_dims=[8],
        distribution_cfg={"class_name": "HeteroscedasticGaussianDistribution", "init_std": 0.5},
    )
    actor(obs, stochastic_output=True)
    previous = tuple(p.detach().reshape(3, 4, 7).clone() for p in actor.output_distribution_params)
    actor(obs[:2], stochastic_output=True)
    algorithm = ReachPPO.__new__(ReachPPO)
    algorithm.actor = actor
    algorithm.desired_kl = 0.01
    algorithm.storage = SimpleNamespace(
        num_envs=4, num_transitions_per_env=3, observations=obs.reshape(3, 4), distribution_params=previous
    )
    monkeypatch.setattr(PPO, "update", lambda self: {})
    diagnostics = algorithm.update()
    assert diagnostics["post_update_kl"] == pytest.approx(0.0, abs=1e-7)
    assert diagnostics["desired_kl"] == 0.01
    assert diagnostics["action_std_joint7"] == pytest.approx(0.5)


def test_direct_actions_are_clipped_before_scaling_and_joint_limits(monkeypatch) -> None:
    from isaaclab_tasks.contrib.nist.mdp.actions import HoldableRelativeJointPositionAction
    from isaaclab_tasks.contrib.nist.reach_mdp import (
        ReachRelativeJointPositionAction,
        ReachRelativeJointPositionActionCfg,
    )

    action = ReachRelativeJointPositionAction.__new__(ReachRelativeJointPositionAction)
    action.cfg = ReachRelativeJointPositionActionCfg(asset_name="robot", joint_names=[".*"])
    limits = torch.tensor([[[-0.1, 0.1]] * 4])
    captured = {}
    action._asset = SimpleNamespace(
        data=SimpleNamespace(
            soft_joint_pos_limits=SimpleNamespace(torch=limits), joint_pos=SimpleNamespace(torch=torch.zeros(1, 4))
        ),
        set_joint_position_target_index=lambda target, joint_ids: captured.update(target=target.clone()),
    )
    action._joint_ids = list(range(4))

    def process_scaled(self, commands):
        self._raw_actions = commands.clone()
        self._held_target = commands * 0.2

    monkeypatch.setattr(HoldableRelativeJointPositionAction, "process_actions", process_scaled)
    action.process_actions(torch.tensor([[-2.0, -0.5, 0.0, 3.0]]))
    action.apply_actions()
    torch.testing.assert_close(action.raw_actions, torch.tensor([[-1.0, -0.5, 0.0, 1.0]]))
    torch.testing.assert_close(captured["target"], torch.tensor([[-0.1, -0.1, 0.0, 0.1]]))


def test_privileged_critic_preserves_minimal_actor_inputs() -> None:
    cfg = resolve_presets(
        load_cfg_from_registry("IsaacContrib-Reach-Franka-NIST", "env_cfg_entry_point"), selected=["privileged_critic"]
    )
    agent = resolve_presets(
        load_cfg_from_registry("IsaacContrib-Reach-Franka-NIST", "rsl_rl_cfg_entry_point"),
        selected=["privileged_critic"],
    )
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["training_state"]}
    assert not hasattr(cfg.observations.policy, "tcp_error")
    assert not hasattr(cfg.observations.policy, "tcp_velocity")
    assert hasattr(cfg.observations.training_state, "tcp_error")
    assert hasattr(cfg.observations.training_state, "tcp_velocity")
    assert cfg.observations.policy.joint_history.params == {"history_length": 5, "include_actions": True}
