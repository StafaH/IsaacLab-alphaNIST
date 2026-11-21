# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the calibrated Rizon and GN01 asset with the USD-authored physics residual.

Usage:
    uv run python examples/assets/flexiv_sysid.py --steps 100 --headless
    uv run python examples/assets/flexiv_sysid.py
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

from isaaclab_assets.robots.flexiv_sysid import FLEXIV_SYSID_USD_PATH, FlexivSysidResidual


def main():
    """Hold the arm near the fit's reference posture while evaluating all residuals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=-1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--srl-library", type=Path, help="Native SRL replay shared library")
    parser.add_argument("--srl-profile", type=Path, help="Source Rizon4s-063867 profile.json")
    parser.add_argument("--srl-urdf", type=Path, help="Source Rizon4s-063867 payload URDF")
    args = parser.parse_args()
    srl_inputs = (args.srl_library, args.srl_profile, args.srl_urdf)
    if any(srl_inputs):
        if not all(srl_inputs):
            parser.error("--srl-library, --srl-profile and --srl-urdf must be supplied together")
        from flexiv_srl_controller import ReferenceController

        profile = json.loads(args.srl_profile.read_text())
        if (
            profile["robot_serial"] != "Rizon4s-063867"
            or profile["sim_joint_names"] != [f"joint{i}" for i in range(1, 8)]
            or profile["joint_names"] != [f"Rizon4s-063867_joint{i}" for i in range(1, 8)]
        ):
            parser.error("SRL requires the Rizon4s-063867 profile in joint1 through joint7 order")
        with ReferenceController(args.srl_library, profile, args.srl_urdf) as controller:
            run(args, controller, profile["initial_q_rad"])
    else:
        run(args)


def run(args, controller=None, initial_positions=None):
    """Step Newton with the selected controller and the USD residual."""
    wp.init()
    stage = Usd.Stage.Open(FLEXIV_SYSID_USD_PATH)
    # Zero gravity approximates the source capture's firmware gravity compensation.
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0, 0.0, 0.0))
    builder.add_usd(stage, floating=False, enable_self_collisions=False)
    model = builder.finalize(device=args.device)
    consumer = FlexivSysidResidual(stage, model)
    q0 = model.joint_q.numpy()
    initial_positions = consumer.reference_positions if initial_positions is None else initial_positions
    q0[consumer.position_indices] = initial_positions
    if controller is not None:
        controller.reset(initial_positions)
        reference_pose = controller.model_pose(initial_positions)
    model.joint_q.assign(q0)
    state, next_state = model.state(), model.state()
    control = model.control()
    command = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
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
        viewer.renderer.window.set_caption("Newton — calibrated Rizon + GN01 — physics SysID consumer")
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
            result = controller.step(q, qd, controller.model_pose(q), target, dt, velocity, acceleration)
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
                print("Newton viewer ready: calibrated Rizon + GN01 with active physics SysID residual")
            time.sleep(0.016)
        step += 1
    if viewer is not None:
        viewer.close()
    mode = "native SRL Cartesian control" if controller is not None else "joint position hold"
    print(f"Completed {step} steps with {mode} and the USD SysID residual")


if __name__ == "__main__":
    main()
