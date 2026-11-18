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
