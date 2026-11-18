# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task boundary and configuration contracts for state-only decision PPO."""

import pytest

from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_state_recipe_is_camera_free_and_retains_vanilla_reset_and_success_contracts() -> None:
    """The new policy recipe does not import historical bank, symmetry, or visual task semantics."""
    base, _ = resolve_task_config("IsaacContrib-Factory-Variant-Franka", None, overrides=[])
    state, runner = resolve_task_config(
        "IsaacContrib-Factory-State-Heteroscedastic-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    for field in ("scene", "events", "terminations"):
        assert getattr(base, field).to_dict() == getattr(state, field).to_dict()
    assert state.actions.arm_action.to_dict() == base.actions.arm_action.to_dict()
    assert state.actions.gripper_action.control_hz == 1.0
    assert state.observations.perception.to_dict() == base.observations.perception.to_dict()
    assert runner.clip_actions is None
    assert state.class_type == base.class_type
    # Normalization is safe because acceptance flags are read from the raw policy group.
    assert runner.actor.obs_normalization
