# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Population and joint selection contracts for optional Factory diagnostics."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import EventManager, EventTermCfg, SceneEntityCfg

from isaaclab_tasks.contrib.nist.mdp.diagnostics import log_joint_control_stats
from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


@pytest.mark.parametrize("joint_ids", [[1, 0], slice(None)])
def test_control_diagnostics_report_selected_values_without_mutating_state(joint_ids) -> None:
    """Known torque clipping and velocity excursions retain their joint labels and units."""
    buffers = {
        "joint_vel": torch.tensor([[3.0, 0.0], [-3.0, 4.0]]),
        "soft_joint_vel_limits": torch.tensor([[6.0, 2.0], [6.0, 2.0]]),
        "applied_torque": torch.tensor([[3.0, 0.0], [3.0, 4.0]]),
        "computed_torque": torch.tensor([[6.0, 0.0], [3.0, 8.0]]),
    }
    original = {key: value.clone() for key, value in buffers.items()}
    robot = SimpleNamespace(
        joint_names=["shoulder", "wrist"],
        data=SimpleNamespace(**{key: SimpleNamespace(torch=value) for key, value in buffers.items()}),
    )
    env = SimpleNamespace(
        scene={"robot": robot},
        extras={"log": {"existing_metric": 7.0}},
        num_envs=2,
        device="cpu",
        sim=SimpleNamespace(is_playing=lambda: True),
    )
    # Reordered joints exercise the mapping from selected columns to metric names.
    cfg = SceneEntityCfg("robot", joint_ids=joint_ids)
    manager = EventManager(
        {"stats": EventTermCfg(func=log_joint_control_stats, mode="diagnostics", params={"asset_cfg": cfg})}, env
    )
    manager.apply("diagnostics")
    log = env.extras["log"]
    expected = {
        "JointVel/rms_shoulder": 3.0,
        "JointVel/rms_wrist": 8.0**0.5,
        "JointVel/util_shoulder": 0.5,
        "JointVel/util_wrist": 2.0**0.5,
        "JointVel/frac_over_limit_wrist": 0.5,
        "JointVel/max_util_wrist": 2.0,
        "Torque/rms_wrist": 8.0**0.5,
        "Torque/rms_computed_wrist": 32.0**0.5,
        "Torque/sat_frac_shoulder": 0.5,
        "Torque/sat_frac_wrist": 0.5,
    }
    for key, value in expected.items():
        torch.testing.assert_close(log[key], torch.tensor(value))
    assert log["existing_metric"] == 7.0

    # Reset replaces the logging dictionary; retained samples must remain independent.
    env.extras["log"] = {}
    manager.apply("diagnostics", env_ids=[1])
    torch.testing.assert_close(env.extras["log"]["Torque/sat_frac_shoulder"], torch.tensor(0.0))
    torch.testing.assert_close(env.extras["log"]["JointVel/rms_wrist"], torch.tensor(4.0))
    for key, value in expected.items():
        torch.testing.assert_close(log[key], torch.tensor(value))
    for key, value in buffers.items():
        torch.testing.assert_close(value, original[key])

    # Simulation data can replace its backing tensor; cache the selection, not sampled values.
    robot.data.soft_joint_vel_limits.torch = torch.ones_like(buffers["soft_joint_vel_limits"])
    manager.apply("diagnostics")
    torch.testing.assert_close(env.extras["log"]["JointVel/util_shoulder"], torch.tensor(3.0))


def test_diagnostics_are_optional_and_have_overridable_cadence() -> None:
    """The selected event survives scalar overrides without changing rewards or resets."""
    task = "IsaacContrib-Factory-Variant-Franka"
    baseline, _ = resolve_task_config(task, None, overrides=[])
    diagnostics, _ = resolve_task_config(
        task,
        None,
        overrides=["presets=joint_diagnostics", "env.events.joint_control_stats.interval_range_s=[0.2,0.2]"],
    )
    base_dict, diagnostics_dict = baseline.to_dict(), diagnostics.to_dict()
    assert base_dict["events"].pop("joint_control_stats") is None
    event = diagnostics_dict["events"].pop("joint_control_stats")
    assert list(event["interval_range_s"]) == [0.2, 0.2]
    assert base_dict == diagnostics_dict
