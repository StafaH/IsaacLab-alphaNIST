# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Behavioral contracts for NIST gripper command timing."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from isaaclab.utils import instantiate
from isaaclab.utils.warp import ProxyArray

from isaaclab_tasks.contrib.nist.mdp.actions_cfg import RateLimitedBinaryJointPositionActionCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _make_action(control_hz: float):
    """Construct the real action against a two-finger articulation interface."""
    joints = ProxyArray(wp.array([0, 1], dtype=wp.int32, device="cpu"))
    robot = SimpleNamespace(
        find_joints=lambda names, *, as_proxy: (joints, ["finger_left", "finger_right"]),
    )
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=0.04, scene={"robot": robot})
    cfg = RateLimitedBinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_.*"],
        open_command_expr={"finger_.*": 0.04},
        close_command_expr={"finger_.*": 0.0},
        control_hz=control_hz,
    )
    return instantiate(cfg, env)


@pytest.mark.parametrize("boolean_commands", [False, True])
def test_gripper_holds_commands_and_resets_individual_environments(boolean_commands: bool) -> None:
    """A reset accepts immediately without advancing the other environment's decision time."""
    action = _make_action(1.0)
    close = torch.full((2, 1), False if boolean_commands else -1.0)
    opened = torch.full((2, 1), True if boolean_commands else 1.0)
    action.process_actions(close)
    torch.testing.assert_close(action.processed_actions, torch.zeros(2, 2))
    torch.testing.assert_close(action.controller_state[:, 1], torch.full((2,), 0.96))

    action.reset([0])
    for _ in range(24):
        action.process_actions(opened)
        torch.testing.assert_close(action.processed_actions, torch.tensor([[0.04, 0.04], [0.0, 0.0]]))
    torch.testing.assert_close(action.controller_state, torch.tensor([[1.0, 0.04], [0.0, 0.0]]))
    action.process_actions(opened)
    torch.testing.assert_close(action.processed_actions, torch.full((2, 2), 0.04))

    action.reset()
    action.process_actions(close)
    torch.testing.assert_close(action.processed_actions, torch.zeros(2, 2))


def test_unlimited_gripper_accepts_every_policy_step() -> None:
    """The unlimited setting preserves immediate binary command processing."""
    action = _make_action(float("inf"))
    for command, expected in [(1.0, 0.04), (-1.0, 0.0), (0.0, 0.04)]:
        action.process_actions(torch.full((2, 1), command))
        torch.testing.assert_close(action.processed_actions, torch.full((2, 2), expected))
        torch.testing.assert_close(action.controller_state[:, 1], torch.zeros(2))


def test_fractional_gripper_period_preserves_average_rate() -> None:
    """A 2.5-step period alternates three- and two-step command intervals."""
    action = _make_action(10.0)
    accepted = []
    for step in range(11):
        action.process_actions(torch.full((2, 1), float(step + 1)))
        if action.raw_actions[0, 0] == step + 1:
            accepted.append(step)
    assert accepted == [0, 3, 5, 8, 10]


@pytest.mark.parametrize("control_hz", [0.0, -1.0, float("nan")])
def test_gripper_rejects_invalid_rates(control_hz: float) -> None:
    """Invalid rates fail at construction, rather than silently holding forever."""
    with pytest.raises(ValueError, match="control_hz.*positive"):
        _make_action(control_hz)


def test_state_terms_use_accepted_commands_and_reset_switch_cost_per_environment() -> None:
    """Ignored requests are free, each episode's first command is free, and arm costs exclude gripper."""
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg

    from isaaclab_tasks.contrib.nist.mdp.decision_control import (
        FactoryAcceptedGripperSwitch,
        factory_arm_action_l2,
        factory_arm_action_rate_l2,
        factory_gripper_controller_state,
        factory_normalized_joint_velocity,
    )

    action = _make_action(12.5)
    env = action._env
    env.action_manager = SimpleNamespace(
        get_term=lambda name: action,
        action=torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0]]).expand(2, -1),
        prev_action=torch.zeros(2, 8),
    )
    reward = FactoryAcceptedGripperSwitch(RewardTermCfg(func=FactoryAcceptedGripperSwitch), env)
    action.process_actions(torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.zeros(2))
    torch.testing.assert_close(factory_gripper_controller_state(env), torch.tensor([[1.0, 0.5], [1.0, 0.5]]))
    action.process_actions(-torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.zeros(2))
    action.reset([0])
    reward.reset([0])
    action.process_actions(-torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(factory_arm_action_l2(env), torch.full((2,), 140.0))
    torch.testing.assert_close(factory_arm_action_rate_l2(env), torch.full((2,), 140.0))

    env.scene["robot"].data = SimpleNamespace(
        joint_vel=SimpleNamespace(torch=torch.tensor([[1.0, -2.0], [3.0, -4.0]])),
        soft_joint_vel_limits=SimpleNamespace(torch=torch.tensor([[2.0, 4.0], [6.0, 8.0]])),
    )
    torch.testing.assert_close(
        factory_normalized_joint_velocity(env, SceneEntityCfg("robot")), torch.tensor([[0.5, -0.5], [0.5, -0.5]])
    )
