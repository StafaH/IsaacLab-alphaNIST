# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare the USD/Newton consumer with the source capture's residual model."""

import newton
import numpy as np
import pytest
import warp as wp

from pxr import Usd

from isaaclab_assets.robots.flexiv_sysid import FLEXIV_SYSID_USD_PATH, FlexivSysidResidual

pytestmark = pytest.mark.kitless


def test_source_torques_and_native_damping_are_applied_once():
    """Protect signs, smooth friction, native units, joint mapping, and command ownership."""
    stage = Usd.Stage.Open(FLEXIV_SYSID_USD_PATH)
    builder = newton.ModelBuilder()
    builder.add_usd(stage, floating=False, enable_self_collisions=False)
    model = builder.finalize(device="cpu")
    consumer = FlexivSysidResidual(stage, model)
    state, control = model.state(), model.control()
    positions = state.joint_q.numpy()
    positions[consumer.position_indices] = consumer.reference_positions + [-0.03, 0.02, -0.01, 0, 0.01, -0.02, 0.03]
    velocities = np.zeros(model.joint_dof_count, dtype=np.float32)
    velocities[consumer.velocity_indices] = [-0.07, -0.02, -0.005, 0, 0.005, 0.02, 0.07]
    state.joint_q.assign(positions)
    state.joint_qd.assign(velocities)
    commanded = np.zeros(model.joint_dof_count, dtype=np.float32)
    commanded[consumer.velocity_indices] = np.arange(1, 8)
    command = wp.array(commanded, dtype=wp.float32, device=model.device)
    control.joint_f.fill_(17.0)
    # Oracle from the source RobotEffects.apply(), before porting the consumer.
    expected = [1.3885037485, 1.9630668405, 2.7549617874, 6.3361567449, 4.4218274081, 6.0565768402, 5.8526189560]
    for _ in range(2):
        consumer.apply(state, control, command)
        total = control.joint_f.numpy() - model.joint_damping.numpy() * velocities
        np.testing.assert_allclose(total[consumer.velocity_indices], expected, rtol=1e-6, atol=2e-6)
        gripper = np.ones(model.joint_dof_count, dtype=bool)
        gripper[consumer.velocity_indices] = False
        np.testing.assert_array_equal(control.joint_f.numpy()[gripper], 17.0)
        np.testing.assert_array_equal(command.numpy(), commanded)
    with pytest.raises(ValueError, match="must not alias"):
        consumer.apply(state, control, control.joint_f)
    # Silently dropping native damping would omit part of the fitted load.
    model.joint_damping.zero_()
    with pytest.raises(ValueError, match="joint_damping differs"):
        FlexivSysidResidual(stage, model)
