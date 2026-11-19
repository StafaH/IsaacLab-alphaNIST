# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve optional Factory control settings through the launch configuration path."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
import warp as wp

from isaaclab.managers import ActionManager
from isaaclab.utils import resolve_matching_names
from isaaclab.utils.warp import ProxyArray

from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


@pytest.mark.parametrize("task", ["IsaacContrib-Factory-Franka", "IsaacContrib-Factory-Variant-Franka"])
def test_gripper_preset_keeps_task_contract_and_runs_through_action_manager(task: str) -> None:
    """Action terms cap physical commands while preserving requested histories and cooldown."""
    baseline, _ = resolve_task_config(task, None, overrides=[])
    controlled, _ = resolve_task_config(
        task,
        None,
        overrides=[
            "presets=rate_limited_gripper",
            "env.actions.gripper_action.control_hz=2.0",
            "env.actions.gripper_action.clip={'panda_finger.*':[0.0,0.03]}",
        ],
    )
    base_dict, controlled_dict = baseline.to_dict(), controlled.to_dict()
    base_actions, controlled_actions = base_dict.pop("actions"), controlled_dict.pop("actions")
    assert base_dict == controlled_dict
    assert base_actions["arm_action"].pop("clip") is None
    controlled_actions["arm_action"].pop("clip")
    assert base_actions["arm_action"] == controlled_actions["arm_action"]

    names = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
    commanded = torch.zeros(3, 9)

    def find_joints(patterns, *, as_proxy, preserve_order=False):
        indices, matched = resolve_matching_names(patterns, names, preserve_order=preserve_order)
        return ProxyArray(wp.array(indices, dtype=wp.int32, device="cpu")), matched

    def set_target(*, target: torch.Tensor, joint_ids) -> None:
        indices = joint_ids if isinstance(joint_ids, torch.Tensor) else wp.to_torch(joint_ids)
        commanded[:, indices] = target

    robot = SimpleNamespace(
        num_joints=9,
        find_joints=find_joints,
        set_joint_position_target_index=set_target,
        data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.full((3, 9), 0.5))),
    )
    env = SimpleNamespace(
        num_envs=3, device="cpu", step_dt=0.04, scene={"robot": robot}, sim=SimpleNamespace(is_playing=lambda: True)
    )
    manager = ActionManager(controlled.actions, env)
    requested = torch.tensor([[100.0] * 8, [-100.0] * 8, [0.5] * 8])
    original = requested.clone()
    manager.process_action(requested)
    manager.apply_action()
    caps = torch.tensor([0.14, 0.14, 0.13, 0.11, 0.21, 0.33, 0.63])
    in_range = torch.tensor([0.01] * 6 + [0.1])
    torch.testing.assert_close(commanded[:, :7], 0.5 + torch.stack((caps, -caps, in_range)))
    torch.testing.assert_close(commanded[:, 7:], torch.tensor([[0.03, 0.03], [0.0, 0.0], [0.03, 0.03]]))
    torch.testing.assert_close(requested, original)
    torch.testing.assert_close(manager.action, original)

    manager.process_action(-requested)
    manager.apply_action()
    torch.testing.assert_close(manager.prev_action, original)
    torch.testing.assert_close(commanded[:, :7], 0.5 + torch.stack((-caps, caps, -in_range)))
    torch.testing.assert_close(commanded[:, 7:], torch.tensor([[0.03, 0.03], [0.0, 0.0], [0.03, 0.03]]))
    manager.reset([0])
    manager.process_action(-requested)
    manager.apply_action()
    torch.testing.assert_close(commanded[:, 7:], torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.03, 0.03]]))


def test_controller_aware_recipe_keeps_physics_and_default_gaussian_policy() -> None:
    """The new policy recipe does not import historical bank, symmetry, or visual task semantics."""
    base, base_runner = resolve_task_config(
        "IsaacContrib-Factory-Variant-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    state, runner = resolve_task_config(
        "IsaacContrib-Factory-ControllerAware-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    for field in ("scene", "events", "terminations"):
        assert getattr(base, field).to_dict() == getattr(state, field).to_dict()
    state_arm, base_arm = state.actions.arm_action.to_dict(), base.actions.arm_action.to_dict()
    state_arm.pop("clip")
    assert base_arm.pop("clip") is None
    assert state_arm == base_arm
    assert state.actions.gripper_action.control_hz == 1.0
    assert state.observations.perception.to_dict() == base.observations.perception.to_dict()
    assert runner.clip_actions is None
    assert state.class_type == base.class_type
    assert (
        gym.spec("IsaacContrib-Factory-State-Heteroscedastic-Franka").entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    )
    assert runner.to_dict() == base_runner.to_dict()
