# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve optional Factory control settings through the launch configuration path."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from isaaclab.managers import ActionManager
from isaaclab.utils import configclass
from isaaclab.utils.warp import ProxyArray

from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


@pytest.mark.parametrize("task", ["IsaacContrib-Factory-Franka", "IsaacContrib-Factory-Variant-Franka"])
def test_gripper_preset_keeps_task_contract_and_runs_through_action_manager(task: str) -> None:
    """The CLI preset selects gripper timing without changing the surrounding task."""
    baseline, _ = resolve_task_config(task, None, overrides=[])
    controlled, _ = resolve_task_config(
        task, None, overrides=["presets=rate_limited_gripper", "env.actions.gripper_action.control_hz=2.0"]
    )
    base_dict, controlled_dict = baseline.to_dict(), controlled.to_dict()
    base_actions, controlled_actions = base_dict.pop("actions"), controlled_dict.pop("actions")
    assert base_dict == controlled_dict
    controlled_actions["arm_action"]["clip"] = None
    assert base_actions["arm_action"] == controlled_actions["arm_action"]

    joints = ProxyArray(wp.array([0, 1], dtype=wp.int32, device="cpu"))
    commanded = torch.empty((1, 2))

    def set_target(*, target: torch.Tensor, joint_ids) -> None:
        commanded.copy_(target)

    robot = SimpleNamespace(
        find_joints=lambda names, *, as_proxy: (joints, ["panda_finger_joint1", "panda_finger_joint2"]),
        set_joint_position_target_index=set_target,
    )
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.04,
        scene={"robot": robot},
        sim=SimpleNamespace(is_playing=lambda: True),
    )

    @configclass
    class GripperOnlyCfg:
        gripper = controlled.actions.gripper_action

    manager = ActionManager(GripperOnlyCfg(), env)
    manager.process_action(torch.ones(1, 1))
    manager.apply_action()
    torch.testing.assert_close(commanded, torch.full((1, 2), 0.04))
    manager.process_action(-torch.ones(1, 1))
    manager.apply_action()
    torch.testing.assert_close(commanded, torch.full((1, 2), 0.04))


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
    assert state.actions.arm_action.replace(clip=None).to_dict() == base.actions.arm_action.to_dict()
    assert state.actions.gripper_action.control_hz == 1.0
    assert state.observations.perception.to_dict() == base.observations.perception.to_dict()
    assert runner.clip_actions is None
    assert state.class_type == base.class_type
    assert runner.to_dict() == base_runner.to_dict()
