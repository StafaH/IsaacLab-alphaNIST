# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay a recorded Franka arm or gripper motion with the s002 Newton model."""

import argparse
import csv
import json
from pathlib import Path

import mujoco_warp._src.smooth as smooth
import newton as nt
import numpy as np
import warp as wp

from pxr import Usd, UsdGeom, UsdPhysics

K = np.array([600, 600, 600, 600, 250, 150, 50], dtype=np.float32)
D = np.array([50, 50, 50, 50, 30, 25, 15], dtype=np.float32)
DEV = "cuda:0"
BLOCK = 32


@wp.kernel
def copy_state(
    q: wp.array(dtype=float),
    v: wp.array(dtype=float),
    p: wp.array2d(dtype=float),
    d: wp.array2d(dtype=float),
    zero: int,
):
    w, j = wp.tid()
    p[w, j] = q[w * 9 + j]
    d[w, j] = v[w * 9 + j] * float(1 - zero)


@wp.kernel
def controller(
    q: wp.array(dtype=float),
    v: wp.array(dtype=float),
    s: wp.array2d(dtype=float),
    g: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    params: wp.array2d(dtype=float),
    f: wp.array(dtype=float),
    state: wp.array2d(dtype=float),
    k: wp.array(dtype=float),
    d: wp.array(dtype=float),
    step: wp.array(dtype=int),
    local: int,
):
    w, j = wp.tid()
    i = w * 9 + j
    if j == 7:
        width = s[step[0] + local, 35]
        next_width = s[step[0] + local + 1, 35]
        target_velocity = (next_width - width) * 500.0
        f[i] = wp.clamp(350.0 * (0.5 * width - q[i]) + 175.0 * (target_velocity - v[i]), -70.0, 70.0)
    elif j == 8:
        f[i] = 0.0
    else:
        gravity = g[w, j]
        old = state[w, j]
        raw = k[j] * (s[step[0] + local, j] - q[i]) - d[j] * v[i] + bias[w, j] - gravity
        limited = old + wp.clamp(raw - old, -0.999999, 0.999999)
        bound = 87.0
        if j >= 4:
            bound = 12.0
        sent = wp.clamp(limited, -bound, bound)
        previous = state[w, j + 7]
        sent = previous + wp.clamp(sent - previous, -0.999999, 0.999999)
        filtered = old + wp.clamp(0.3858695 * (sent - old), -0.999999, 0.999999)
        state[w, j] = filtered
        state[w, j + 7] = sent
        loss = params[j, 0] + params[j, 1] * v[i] + params[j, 2] * wp.tanh(v[i] / 0.015)
        f[i] = filtered + gravity - loss


@wp.kernel
def observe(
    v: wp.array(dtype=float),
    q2: wp.array(dtype=float),
    v2: wp.array(dtype=float),
    params: wp.array2d(dtype=float),
    g: wp.array2d(dtype=float),
    state: wp.array2d(dtype=float),
    traces: wp.array2d(dtype=float),
    step: wp.array(dtype=int),
    local: int,
):
    w, j = wp.tid()
    tick = step[0] + local
    i = w * 9 + j
    accel = (v2[i] - v[i]) * 1000.0
    # Ideal output torque with nominal/fitted reflected armature and passive losses upstream of the sensor.
    torque = (
        state[w, j]
        + g[w, j]
        - params[j, 3] * accel
        - params[j, 0]
        - params[j, 1] * v[i]
        - params[j, 2] * wp.tanh(v[i] / 0.015)
    )
    traces[tick, j] = q2[i]
    traces[tick, 7 + j] = torque
    traces[tick, 14 + j] = state[w, j]
    if j == 0:
        traces[tick, 21] = q2[w * 9 + 7] + q2[w * 9 + 8]


def add_workcell(builder: nt.ModelBuilder, taskboard: Path):
    """Measured AlphaNIST bench, mounting mat, NIST taskboard and floor."""
    stage = Usd.Stage.Open(str(taskboard))
    stage.SetEditTarget(stage.GetSessionLayer())
    # Import as static geometry, preserving collision meshes with their authored transforms.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False).Set(False)
    dofs = len(builder.joint_q)
    builder.add_usd(
        stage,
        xform=wp.transform(wp.vec3(0.3385 - 0.197176, -0.19145, 0.009), wp.quat(1, 0, 0, 0)),
        floating=False,
        only_load_enabled_rigid_bodies=True,
        parse_mujoco_options=False,
        force_show_colliders=True,
    )
    assert len(builder.joint_q) == dofs
    for label, center, size, color in (
        ("measured_bench", (0.476, 0.0635, -0.0317), (0.762, 1.524, 0.038), (0.53, 0.39, 0.24)),
        ("mount_board", (0.3385, 0.0, -0.00635), (1.037, 0.9144, 0.0127), (0.045, 0.047, 0.050)),
    ):
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(*center), wp.quat_identity()),
            hx=size[0] / 2,
            hy=size[1] / 2,
            hz=size[2] / 2,
            label=label,
            color=wp.vec3(*color),
        )
    builder.add_ground_plane(height=-0.7493)


def build_arm(asset_dir: Path, wrist: bool, taskboard: Path | None):
    name = "franka_panda_alphanist_fmb_d405" if wrist else "franka_panda_alphanist"
    stage = Usd.Stage.Open(str(asset_dir / (name + ".usda")))
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physics")
    b = nt.ModelBuilder()
    nt.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.add_usd(stage, enable_self_collisions=False, load_visual_shapes=wrist)
    assert len(b.joint_q) == 9 and [
        x.rsplit("/", 1)[-1] for x in b.joint_label if x.rsplit("/", 1)[-1].startswith("panda_joint")
    ] == [f"panda_joint{j}" for j in range(1, 8)]
    assert abs(b.body_mass[8] - (0.906 if wrist else 0.73)) < 1e-6
    assert b._equality_constraint_count >= 1
    for i in range(9):
        b.joint_target_ke[i] = b.joint_target_kd[i] = b.joint_damping[i] = b.joint_friction[i] = 0.0
        b.joint_target_mode[i] = int(nt.JointTargetMode.NONE)
        b.joint_armature[i] = 0.1 if i >= 7 else 0.0
        b.joint_q[i] = 0.03 if i >= 7 else 0.0
    if wrist and taskboard is not None:
        add_workcell(b, taskboard)
    if not wrist:
        # The Desk mass includes the complete hand. Disable the duplicate finger contribution to feedforward.
        for i in (9, 10):
            b.body_mass[i] = 1e-6
            b.body_inertia[i] = wp.mat33(1e-9, 0.0, 0.0, 0.0, 1e-9, 0.0, 0.0, 0.0, 1e-9)
        flange_to_hand = wp.transform_get_rotation(b.joint_X_p[8])
        inv = wp.quat_inverse(flange_to_hand)
        b.body_com[8] = wp.quat_rotate(inv, wp.vec3(-0.01, 0.0, 0.03))
        rotation = np.array(wp.quat_to_matrix(inv)).reshape(3, 3)
        b.body_inertia[8] = wp.mat33(*(rotation @ np.diag([0.001, 0.0025, 0.0017]) @ rotation.T).ravel())
    return b


class Replay:
    """Advance the wrist-equipped plant with a separate Desk hand feedforward model."""

    def __init__(self, signals: np.ndarray, coefficients: np.ndarray, asset_dir: Path, taskboard: Path):
        self.blocks = (len(signals) - 2) // BLOCK + 1
        steps = self.blocks * BLOCK
        data = np.pad(signals, ((0, steps + 1 - len(signals)), (0, 0)), mode="edge")
        self.signal = wp.array(data, dtype=float, device=DEV)
        self.traces = wp.zeros((steps, 22), dtype=float, device=DEV)
        self.param = wp.array(coefficients.astype(np.float32), dtype=float, device=DEV)
        self.step = wp.zeros(1, dtype=int, device=DEV)
        self.gravity = wp.zeros((1, 9), dtype=float, device=DEV)
        self.k = wp.array(K, device=DEV)
        self.d = wp.array(D, device=DEV)
        self.state = wp.zeros((1, 14), dtype=float, device=DEV)
        self.initial_state = data[None, 0, 21:35].copy()
        builds = []
        for wrist in (True, False):
            b = nt.ModelBuilder()
            nt.solvers.SolverMuJoCo.register_custom_attributes(b)
            b.replicate(build_arm(asset_dir, wrist, taskboard), copy_count=1)
            b.joint_q[:] = [*data[0, 7:14].tolist(), 0.03, 0.03]
            b.joint_qd[:] = [*data[0, 14:21].tolist(), 0.0, 0.0]
            if wrist:
                b.joint_armature[:7] = coefficients[:, 3].tolist()
            with wp.ScopedDevice(DEV):
                m = b.finalize(device=DEV)
                solver = nt.solvers.SolverMuJoCo(
                    m,
                    disable_contacts=not wrist,
                    use_mujoco_contacts=True,
                    integrator="implicitfast",
                    iterations=10,
                    ls_iterations=8,
                    nconmax=64,
                    njmax=120,
                )
            assert solver.mjw_data.qpos.shape == (1, 9)
            builds.append((m, solver))
        (self.model, self.solver), (self.comp_model, self.comp) = builds
        self.initial = self.model.state()
        nt.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.initial)
        self.a = self.model.state()
        self.b = self.model.state()
        self.control = self.model.control()
        self.reset()
        self.block()
        self.reset()
        with wp.ScopedCapture(device=DEV) as capture:
            self.block()
        self.graph = capture.graph

    def reset(self):
        self.a.assign(self.initial)
        self.b.assign(self.initial)
        self.solver.reset(self.a)
        self.step.zero_()
        self.state.assign(self.initial_state)

    def block(self):
        a, b = self.a, self.b
        cm, cd = self.comp.mjw_model, self.comp.mjw_data
        dim = (1, 9)
        for i in range(BLOCK):
            wp.launch(copy_state, dim, inputs=[a.joint_q, a.joint_qd, cd.qpos, cd.qvel, 1], device=DEV)
            smooth.kinematics(cm, cd)
            smooth.com_pos(cm, cd)
            smooth.com_vel(cm, cd)
            smooth.rne(cm, cd)
            wp.copy(self.gravity, cd.qfrc_bias)
            wp.launch(copy_state, dim, inputs=[a.joint_q, a.joint_qd, cd.qpos, cd.qvel, 0], device=DEV)
            smooth.com_vel(cm, cd)
            smooth.rne(cm, cd)
            wp.launch(
                controller,
                dim,
                inputs=[
                    a.joint_q,
                    a.joint_qd,
                    self.signal,
                    self.gravity,
                    cd.qfrc_bias,
                    self.param,
                    self.control.joint_f,
                    self.state,
                    self.k,
                    self.d,
                    self.step,
                    i,
                ],
                device=DEV,
            )
            self.solver.step(a, b, self.control, None, 0.001)
            wp.launch(
                observe,
                (1, 7),
                inputs=[
                    a.joint_qd,
                    b.joint_q,
                    b.joint_qd,
                    self.param,
                    self.gravity,
                    self.state,
                    self.traces,
                    self.step,
                    i,
                ],
                device=DEV,
            )
            a, b = b, a

    def run(self) -> np.ndarray:
        self.reset()
        for i in range(self.blocks):
            self.step.assign(np.array([i * BLOCK], dtype="i"))
            wp.capture_launch(self.graph)
        return self.traces.numpy()


def read_arm(recording: Path) -> tuple[np.ndarray, np.ndarray]:
    """Use recorded commands at 1 kHz, holding commands through missing ticks."""
    with np.load(recording) as data:
        time = data["t"] - data["t"][0]
        ticks = np.rint(time * 1000).astype(int)
        if len(ticks) < 2 or np.any(np.diff(ticks) <= 0) or np.any(np.abs(time - ticks / 1000) >= 1e-4):
            raise ValueError("Expected increasing 1 kHz capture ticks")
        grid = np.arange(ticks[-1] + 1)
        held = np.searchsorted(ticks, grid, side="right") - 1
        channels = [
            np.column_stack([np.interp(grid, ticks, channel) for channel in data[name].T])
            for name in ("q", "dq", "tau_J_d", "tau_sent")
        ]
        signals = np.column_stack([data["q_target"][held], *channels, np.full(len(grid), 0.06)]).astype(np.float32)
    return signals, ticks


def read_gripper(recording: Path, delay: float, speed_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Build finger width references from accepted bridge commands."""
    with (recording.parent / "bridge_log.csv").open() as stream:
        starts = [row for row in csv.DictReader(stream) if row["event"] == "start"]
    with (recording / "moves.csv").open() as stream:
        moves = list(csv.DictReader(stream))
    sent = np.array([float(row["t_wall_sent"]) for row in moves])
    origin = sent[0] - 0.5
    grid = np.arange(round((sent[-1] + 2 - origin) * 1000) + 1) * 0.001
    width = np.full_like(grid, float(moves[0]["from_width"]))
    for stamp, move in zip(sent, moves, strict=True):
        start = min(starts, key=lambda row: abs(float(row["t_wall"]) - stamp))
        accepted = float(start["t_wall"])
        goal = float(move["width"])
        if abs(accepted - stamp) >= 0.1 or abs(float(start["b"]) - goal) >= 1e-5:
            raise ValueError(f"No matching bridge start for command sent at {stamp}")
        initial = float(move["from_width"])
        mask = grid >= accepted - origin
        travel = np.maximum(0, grid[mask] - (accepted - origin) - delay) * speed_ratio * float(move["speed"])
        width[mask] = initial + np.sign(goal - initial) * np.minimum(abs(goal - initial), travel)

    # Arm pose held during the s002 gripper recordings.
    pose = [0.00871, -0.10368, -0.00794, -1.49139, -0.00083, 1.38774, 0.0]
    signals = np.zeros((len(grid), 36), dtype=np.float32)
    signals[:, :7] = pose
    signals[:, 7:14] = pose
    signals[:, 35] = width
    return signals, np.arange(len(grid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    recordings = parser.add_mutually_exclusive_group(required=True)
    recordings.add_argument("--arm-recording", type=Path, help="Path to joined_1khz.npz")
    recordings.add_argument("--gripper-recording", type=Path, help="Directory containing moves.csv")
    parser.add_argument("--asset-dir", required=True, type=Path, help="FrankaEmika asset directory from PR #28")
    parser.add_argument(
        "--taskboard-usd", required=True, type=Path, help="NIST taskboard USD with resolved dependencies"
    )
    parser.add_argument("--output", required=True, type=Path, help="Output NPZ file")
    parser.add_argument("--model", choices=("nominal", "calibrated"), default="nominal")
    args = parser.parse_args()
    preset = json.loads(Path(__file__).with_name("franka_s002_calibrated.json").read_text())
    if args.arm_recording is not None:
        signals, ticks = read_arm(args.arm_recording)
        arm = preset["arm"][args.model]
    else:
        gripper = preset["gripper"][args.model]
        signals, ticks = read_gripper(args.gripper_recording, gripper["delay_s"], gripper["speed_ratio"])
        # Gripper validation held the arm with the nominal arm model.
        arm = preset["arm"]["nominal"]

    wp.init()
    wp.set_device(DEV)
    replay = Replay(signals, np.asarray(arm), args.asset_dir, args.taskboard_usd)
    prediction = replay.run()[: len(signals) - 1]
    if not np.isfinite(prediction).all():
        raise RuntimeError("Newton produced non-finite replay values")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(
            stream,
            time_s=np.arange(1, len(signals)) * 0.001,
            input_ticks=ticks,
            model=args.model,
            session=preset["session"],
            joint_names=preset["joint_names"],
            target_q_rad=signals[:-1, :7],
            q_rad=prediction[:, :7],
            link_torque_proxy_nm=prediction[:, 7:14],
            filtered_torque_command_nm=prediction[:, 14:21],
            target_width_m=signals[:-1, 35],
            width_m=prediction[:, 21],
        )


if __name__ == "__main__":
    main()
