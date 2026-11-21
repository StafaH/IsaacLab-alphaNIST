# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton runtime consumer for the USD-authored Flexiv physics SysID results."""

from pathlib import Path

import newton
import numpy as np
import warp as wp

from pxr import Usd

FLEXIV_SYSID_USD_PATH = str(Path(__file__).parent / "data/flexiv/rizon4s_mr8424_sysid.usda")
"""Local calibrated arm and GN01 assembly with the Nov 19 physics fit."""


@wp.kernel
def _apply_residual(
    position_indices: wp.array[int],
    velocity_indices: wp.array[int],
    bias: wp.array[float],
    coulomb: wp.array[float],
    stiffness: wp.array[float],
    reference: wp.array[float],
    smoothing: wp.array[float],
    position: wp.array[float],
    velocity: wp.array[float],
    command: wp.array[float],
    effort: wp.array[float],
):
    i = wp.tid()
    dof = velocity_indices[i]
    load = (
        bias[i]
        + coulomb[i] * wp.tanh(velocity[dof] / smoothing[i])
        + stiffness[i] * (position[position_indices[i]] - reference[i])
    )
    effort[dof] = command[dof] - load


class FlexivSysidResidual:
    """Apply the USD's residual torques to one native Newton arm at each physics step.

    Native Newton damping supplies the viscous term; native armature supplies the
    added inertia. Both must remain as authored in the USD. This consumer adds
    bias, smooth Coulomb friction, and posture-dependent loads. It does not supply
    a controller, gravity compensation, or effort clipping. The gripper is untouched.

    Args:
        stage: Stage containing the SysID asset as its default prim.
        model: Single-assembly Newton model imported from that stage. Replicated
            models and joint path remapping are not supported.
    """

    def __init__(self, stage: Usd.Stage, model: newton.Model):
        root = stage.GetDefaultPrim()
        joints = [stage.GetPrimAtPath(f"{root.GetPath()}/joints/joint{i}") for i in range(1, 8)]
        parameters = {}
        for name in (
            "load_bias_nm",
            "coulomb_nm",
            "load_stiffness_nm_rad",
            "load_reference_q_rad",
            "coulomb_smoothing_rad_s",
            "viscous_nm_s_rad",
            "armature_kg_m2",
        ):
            values = [joint.GetAttribute(f"sysid:{name}").Get() for joint in joints]
            if any(value is None for value in values) or not np.isfinite(values).all():
                raise ValueError(f"Missing or non-finite USD SysID parameter: {name}")
            parameters[name] = np.asarray(values, dtype=np.float32)
        if np.any(parameters["coulomb_smoothing_rad_s"] <= 0):
            raise ValueError("USD Coulomb smoothing velocity must be positive")
        labels = list(model.joint_label)
        paths = [str(joint.GetPath()) for joint in joints]
        if any(labels.count(path) != 1 for path in paths):
            raise ValueError("SysID consumer requires exactly one matching arm with unchanged USD joint paths")
        joint_ids = [labels.index(path) for path in paths]
        q_start = model.joint_q_start.numpy()
        qd_start = model.joint_qd_start.numpy()
        self.position_indices = q_start[joint_ids]
        self.velocity_indices = qd_start[joint_ids]
        self.reference_positions = parameters["load_reference_q_rad"]
        for field, source in (("joint_damping", "viscous_nm_s_rad"), ("joint_armature", "armature_kg_m2")):
            actual = getattr(model, field).numpy()[self.velocity_indices]
            if not np.allclose(actual, parameters[source], rtol=1e-6, atol=1e-8):
                raise ValueError(f"Newton {field} differs from the USD fit; preserve native damping and armature")
        self._dof_count = model.joint_dof_count
        self._device = model.device
        self._position_indices = wp.array(self.position_indices, dtype=wp.int32, device=model.device)
        self._velocity_indices = wp.array(self.velocity_indices, dtype=wp.int32, device=model.device)
        self._parameters = [
            wp.array(parameters[name], dtype=wp.float32, device=model.device)
            for name in (
                "load_bias_nm",
                "coulomb_nm",
                "load_stiffness_nm_rad",
                "load_reference_q_rad",
                "coulomb_smoothing_rad_s",
            )
        ]

    def apply(self, state: newton.State, control: newton.Control, command: wp.array) -> None:
        """Write command minus residual load into the arm's ``control.joint_f``.

        Call before every solver step using its current state. ``command`` is a
        separate float32 array in model DOF order, including any gripper DOFs.
        It must contain the original controller effort, without these residuals.
        Repeated calls replace arm efforts rather than accumulating loads.
        """
        if command.shape != (self._dof_count,) or command.device != self._device or command.dtype != wp.float32:
            raise ValueError("Command must be a float32 array in model DOF order on the model device")
        if command.ptr == control.joint_f.ptr:
            raise ValueError("Command must not alias control.joint_f; residuals would accumulate")
        wp.launch(
            _apply_residual,
            dim=7,
            inputs=[
                self._position_indices,
                self._velocity_indices,
                *self._parameters,
                state.joint_q,
                state.joint_qd,
                command,
            ],
            outputs=[control.joint_f],
            device=self._device,
        )
