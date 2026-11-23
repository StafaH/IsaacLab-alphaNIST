# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the Rizon4s/GN01 with nominal or calibrated actuator parameters.

Usage:
    uv run python scripts/sysid/replay_flexiv_calibrated.py --steps 100 --headless
    uv run python scripts/sysid/replay_flexiv_calibrated.py --model nominal
"""

import argparse
import json
import math
import time
from pathlib import Path

import newton
import numpy as np
import warp as wp

from pxr import Usd

from isaaclab.assets import ArticulationCfg
from isaaclab.utils.string import resolve_matching_names, resolve_matching_names_values

from isaaclab_tasks.contrib.nist.robots.flexiv_nominal_cfg import FLEXIV_ARM_JOINT_NAMES, FLEXIV_RIZON4S_SRL_CFG
from isaaclab_tasks.contrib.nist.robots.flexiv_nov19_calibrated_cfg import FLEXIV_RIZON4S_CALIBRATED_CFG
from isaaclab_tasks.contrib.nist.robots.flexiv_srl_actuator import flexiv_srl_residual_torque


class Replay:
    """Build one native Newton plant from an articulation config and cache its residual buffers.

    Native damping supplies viscous losses; native armature supplies reflected
    inertia. The per-step kernel adds bias, spring load and smooth friction.
    The external controller owns commanded effort and firmware compensation.
    """

    def __init__(self, cfg: ArticulationCfg, device: str):
        self.stage = Usd.Stage.Open(cfg.spawn.usd_path)
        # Match the source capture's approximation of firmware gravity compensation.
        builder = newton.ModelBuilder(gravity=wp.vec3(0.0, 0.0, 0.0))
        builder.add_usd(self.stage, floating=False, enable_self_collisions=False)
        arm = cfg.actuators["arm"]
        joint_ids, joint_names = resolve_matching_names(
            arm.joint_names_expr, [path.rsplit("/", 1)[-1] for path in builder.joint_label], preserve_order=True
        )
        if joint_names != list(FLEXIV_ARM_JOINT_NAMES):
            raise ValueError("SRL replay requires joint1 through joint7 in controller order")
        self.position_indices = np.asarray(builder.joint_q_start)[joint_ids]
        self.velocity_indices = np.asarray(builder.joint_qd_start)[joint_ids]
        # Resolve once, in SI units, using the same joint-name rules as Franka replay.
        parameters = np.zeros((7, 7), dtype=np.float64)
        for row, value in zip(
            parameters,
            (
                arm.torque_bias,
                arm.coulomb_friction,
                arm.load_stiffness,
                arm.load_reference,
                arm.coulomb_smoothing,
                arm.viscous_friction,
                arm.armature,
            ),
            strict=True,
        ):
            if isinstance(value, dict):
                indices, _, values = resolve_matching_names_values(value, joint_names)
                row[indices] = values
            else:
                row.fill(value)
        if not np.isfinite(parameters).all() or np.any(parameters[4] <= 0):
            raise ValueError("SRL plant parameters must be finite with positive Coulomb smoothing")
        for index, dof in enumerate(self.velocity_indices):
            builder.joint_damping[dof] = parameters[5, index]
            builder.joint_armature[dof] = parameters[6, index]
            # The external SRL effort replaces arm drives; leave all gripper drives intact.
            builder.joint_target_ke[dof] = builder.joint_target_kd[dof] = 0.0
        self.model = builder.finalize(device=device)
        self.reference_positions = parameters[3].astype(np.float32)
        self._q_indices = wp.array(self.position_indices, dtype=wp.int32, device=device)
        self._qd_indices = wp.array(self.velocity_indices, dtype=wp.int32, device=device)
        self._parameters = [wp.array(row, dtype=wp.float32, device=device) for row in parameters[:5]]

    def apply(self, state: newton.State, control: newton.Control, command: wp.array) -> None:
        """Write command minus residual to arm DOFs, preserving input and gripper effort."""
        if (
            command.shape != (self.model.joint_dof_count,)
            or command.device != self.model.device
            or command.dtype != wp.float32
        ):
            raise ValueError("Command must be a float32 array in model DOF order on the model device")
        if command.ptr == control.joint_f.ptr:
            raise ValueError("Command must not alias control.joint_f; residuals would accumulate")
        wp.launch(
            flexiv_srl_residual_torque,
            dim=7,
            inputs=[self._q_indices, self._qd_indices, *self._parameters, state.joint_q, state.joint_qd, command],
            outputs=[control.joint_f],
            device=self.model.device,
        )


def simulated_tcp_pose(state: newton.State, flange_index: int, tcp_offset_m: float) -> np.ndarray:
    """Get the TCP's world position and XYZW orientation from the simulated flange."""
    pose = state.body_q.numpy()[flange_index].astype(np.float64)
    offset = wp.quat_rotate(wp.quat(*pose[3:]), wp.vec3(0.0, 0.0, tcp_offset_m))
    pose[:3] += np.asarray(offset)
    return pose


def main():
    """Select a standard robot config and run joint hold or native SRL control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=-1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", choices=("nominal", "calibrated"), default="calibrated")
    parser.add_argument("--srl-library", type=Path, help="Native SRL replay shared library")
    parser.add_argument("--srl-profile", type=Path, help="Source Rizon4s-063867 profile.json")
    parser.add_argument("--srl-urdf", type=Path, help="Source Rizon4s-063867 payload URDF")
    parser.add_argument(
        "--srl-max-tcp-error-mm", type=float, help="Fail the SRL run if peak simulated TCP error exceeds this limit"
    )
    args = parser.parse_args()
    srl_inputs = (args.srl_library, args.srl_profile, args.srl_urdf)
    limit = args.srl_max_tcp_error_mm
    if limit is not None and (not all(srl_inputs) or not math.isfinite(limit) or limit <= 0 or args.steps == 0):
        parser.error("--srl-max-tcp-error-mm requires SRL mode, a positive finite limit and at least one step")
    if any(srl_inputs):
        if not all(srl_inputs):
            parser.error("--srl-library, --srl-profile and --srl-urdf must be supplied together")
        from flexiv_srl_controller import ReferenceController

        profile = json.loads(args.srl_profile.read_text())
        if (
            profile["robot_serial"] != "Rizon4s-063867"
            or profile["sim_joint_names"] != list(FLEXIV_ARM_JOINT_NAMES)
            or profile["joint_names"] != [f"Rizon4s-063867_joint{i}" for i in range(1, 8)]
        ):
            parser.error("SRL requires the Rizon4s-063867 profile in joint1 through joint7 order")
        with ReferenceController(args.srl_library, profile, args.srl_urdf) as controller:
            run(args, controller, profile)
    else:
        run(args)


def run(args, controller=None, profile=None):
    """Step Newton with the selected controller and config-owned residual."""
    wp.init()
    cfg = FLEXIV_RIZON4S_CALIBRATED_CFG if args.model == "calibrated" else FLEXIV_RIZON4S_SRL_CFG
    consumer = Replay(cfg, args.device)
    model = consumer.model
    q0 = model.joint_q.numpy()
    initial_positions = consumer.reference_positions if profile is None else profile["initial_q_rad"]
    q0[consumer.position_indices] = initial_positions
    model.joint_q.assign(q0)
    state, next_state = model.state(), model.state()
    control = model.control()
    command = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    squared_tcp_error = peak_tcp_error = 0.0
    if controller is not None:
        flange_index = model.body_label.index(f"{consumer.stage.GetDefaultPrim().GetPath()}/flange")
        tcp_offset_m = profile["tcp_offset_m"]
        reference_pose = simulated_tcp_pose(state, flange_index, tcp_offset_m)
        controller_pose = controller.model_pose(initial_positions)
        position_gap = np.linalg.norm(reference_pose[:3] - controller_pose[:3])
        orientation_dot = abs(np.dot(reference_pose[3:], controller_pose[3:])) / (
            np.linalg.norm(reference_pose[3:]) * np.linalg.norm(controller_pose[3:])
        )
        orientation_gap = 2.0 * np.arccos(np.clip(orientation_dot, 0.0, 1.0))
        # Match the source SRL replay's controller-to-simulator FK limits.
        if not (position_gap <= 1e-5 and orientation_gap <= 1e-4):
            raise RuntimeError(
                f"Controller and simulated TCP disagree at reset: {position_gap:g} m, {orientation_gap:g} rad"
            )
        controller.reset(initial_positions)
    solver = newton.solvers.SolverMuJoCo(
        model,
        disable_contacts=True,
        use_mujoco_contacts=True,
        integrator="implicitfast",
        iterations=10,
        ls_iterations=4,
    )
    viewer = None
    if not args.headless:
        from newton.viewer import ViewerGL

        viewer = ViewerGL(width=1280, height=960, vsync=True)
        viewer.renderer.window.set_caption(f"Newton — {args.model} Rizon + GN01 — SysID replay")
        viewer.set_model(model)
        viewer.set_camera(wp.vec3(1.45, 1.45, 1.25), pitch=-19.0, yaw=-135.0)
    dt = 0.001
    step = 0
    effort = np.zeros(model.joint_dof_count, dtype=np.float32)
    while (args.steps < 0 or step < args.steps) and (viewer is None or viewer.is_running()):
        q = state.joint_q.numpy()[consumer.position_indices]
        qd = state.joint_qd.numpy()[consumer.velocity_indices]
        if controller is None:
            effort[consumer.velocity_indices] = 80.0 * (consumer.reference_positions - q) - 8.0 * qd
        else:
            # Small world-X excursion with analytic velocity and acceleration.
            omega = 2.0 * math.pi * 0.5
            phase = omega * step * dt
            target = reference_pose.copy()
            target[0] += 0.005 * (1.0 - math.cos(phase))
            velocity, acceleration = np.zeros(6), np.zeros(6)
            velocity[0] = 0.005 * omega * math.sin(phase)
            acceleration[0] = 0.005 * omega**2 * math.cos(phase)
            measured_pose = simulated_tcp_pose(state, flange_index, tcp_offset_m)
            tcp_error = float(np.linalg.norm(measured_pose[:3] - target[:3]))
            squared_tcp_error += tcp_error**2
            peak_tcp_error = max(peak_tcp_error, tcp_error)
            result = controller.step(q, qd, measured_pose, target, dt, velocity, acceleration)
            if result["stopped"] or result["status"] or not np.isfinite(result["torque"]).all():
                raise RuntimeError(f"SRL returned invalid effort or failed at step {step}: {result}")
            effort[consumer.velocity_indices] = result["torque"]
        command.assign(effort)
        state.clear_forces()
        consumer.apply(state, control, command)
        solver.step(state, next_state, control, None, dt)
        state, next_state = next_state, state
        if not np.isfinite(state.joint_q.numpy()).all():
            raise RuntimeError(f"Non-finite joint state after step {step}")
        if viewer is not None and step % 16 == 0:
            viewer.begin_frame(step * dt)
            viewer.log_state(state)
            viewer.end_frame()
            if step == 0:
                print(f"Newton viewer ready: {args.model} Rizon + GN01 with config-owned SysID residual")
            time.sleep(0.016)
        step += 1
    if viewer is not None:
        viewer.close()
    if controller is not None and step:
        rms_mm = 1000.0 * math.sqrt(squared_tcp_error / step)
        peak_mm = 1000.0 * peak_tcp_error
        print(f"Simulated TCP position error: RMS {rms_mm:.3f} mm, peak {peak_mm:.3f} mm")
        limit = args.srl_max_tcp_error_mm
        if limit is not None and peak_mm > limit:
            raise RuntimeError(f"Simulated TCP peak error {peak_mm:.3f} mm exceeds {limit:g} mm")
    mode = "native SRL Cartesian control" if controller is not None else "joint position hold"
    print(f"Completed {step} steps with {mode} and the {args.model} SysID config")


if __name__ == "__main__":
    main()
