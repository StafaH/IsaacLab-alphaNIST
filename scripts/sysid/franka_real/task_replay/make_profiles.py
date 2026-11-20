# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert logged sim rollouts into 200 Hz arm profiles for player.py.

Each 100 Hz sim target is held for two 200 Hz samples (the sim held it for one 10 ms physics step). The whole
trajectory is lifted LIFT m in base z (orientation kept) with damped least squares, since the board is removed and
nothing stops the open-loop target. Usage: make_profiles.py <sim_dir> <out_dir> <lift_m> <delta_scale> <episode files...>
delta_scale scales the policy part of each target: q + s * (target - q).
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from robot_descriptions.loaders.yourdfpy import load_robot_description

SIM, OUT, LIFT, SCALE, FILES = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    float(sys.argv[3]),
    float(sys.argv[4]),
    sys.argv[5:],
)
LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
TIP = np.array([0, 0, 0.1037])
FINGERS = 0.03
HOLD_S = 1.0
u = load_robot_description("panda_description")
n = len(u.actuated_joint_names)


def fk(q):
    u.update_cfg(np.r_[q, [0.02] * (n - 7)])
    return u.get_transform("panda_hand", "panda_link0")


def pose_err(T, Tt):
    dp = Tt[:3, 3] - T[:3, 3]
    R = Tt[:3, :3] @ T[:3, :3].T
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return np.r_[dp, w]


def lift(q, dq0):
    T0 = fk(q)
    Tt = T0.copy()
    Tt[2, 3] += LIFT
    x = q + dq0
    for _ in range(4):
        T = fk(x)
        e = pose_err(T, Tt)
        if np.linalg.norm(e) < 1e-6:
            break
        J = np.zeros((6, 7))
        for j in range(7):
            h = np.zeros(7)
            h[j] = 1e-5
            J[:, j] = pose_err(T, fk(x + h)) / 1e-5
        x = x + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
    return x


def tip_z(q):
    T = fk(q)
    return (T[:3, :3] @ TIP + T[:3, 3])[2]


OUT.mkdir(parents=True, exist_ok=True)
manifest = []
for name in FILES:
    d = np.load(SIM / name)
    q = d["q"].astype(float)
    qt = q + SCALE * (d["q_target"].astype(float) - q)
    seq = np.vstack([np.repeat(q[:1], int(HOLD_S * 100), 0), qt, np.repeat(qt[-1:], int(HOLD_S * 100), 0)])
    out, dq = [], np.zeros(7)
    for row in seq:
        x = lift(row, dq) if LIFT else row
        dq = x - row
        out.append(x)
    out = np.array(out)
    n_clipped = int(((out < LO + 0.05) | (out > HI - 0.05)).sum())
    out = np.clip(out, LO + 0.05, HI - 0.05)  # sim saturates against the joint limit; player needs 0.05 rad margin
    out = np.repeat(out, 2, 0)  # 100 Hz -> 200 Hz zero-order hold
    t = np.arange(len(out)) / 200.0
    stem = Path(name).stem.split("_", 1)[1] + "_" + Path(name).stem.split("_", 1)[0]
    with open(OUT / f"task_{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["time_s"] + [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
        )
        for ti, r in zip(t, out):
            w.writerow([f"{ti:.9f}"] + [f"{v:.9f}" for v in r] + [f"{FINGERS:.9f}"] * 2)
    step = np.abs(np.diff(out[::2], axis=0)).max(0)
    zs = [tip_z(r) for r in out[::8]]
    lim_margin = float(min((out - LO).min(), (HI - out).min()))
    manifest.append(
        dict(
            file=f"task_{stem}.csv",
            source=name,
            variant=str(d["variant"]),
            sim_termination=str(d["termination"]),
            duration_s=float(t[-1]),
            lift_m=LIFT,
            delta_scale=SCALE,
            min_tip_z_m=float(min(zs)),
            joint_limit_margin_rad=lim_margin,
            targets_clipped_to_limit=n_clipped,
            max_target_step_per_10ms_rad=step.round(4).tolist(),
            max_target_minus_q_rad=np.abs(qt - q).max(0).round(4).tolist(),
            gripper_policy_steps=np.asarray(d["finger_target"])[::4, 0].round(3).tolist(),
        )
    )
    print(
        f"{stem:28s} {t[-1]:5.2f}s min_tip_z={min(zs):+.3f} limit_margin={lim_margin:.3f} clipped={n_clipped} max_step={step.max():.3f}",
        flush=True,
    )
(OUT / "manifest.json").write_text(
    json.dumps(
        dict(
            sample_hz=200,
            source="AlphaNIST model_27000, IsaacContrib-Factory-Variant-Franka, Newton, seed 7",
            note="Sim arm targets re-based on q every 10 ms physics step (target = q + scale*a); each held 2 samples. "
            "1 s holds at start (sim initial q) and end. Targets clipped to joint limits - 0.05 rad. Lifted lift_m in base z for board-removed replay. "
            "Fingers are not replayed; gripper_policy_steps is the sim finger command per 25 Hz policy step.",
            profiles=manifest,
        ),
        indent=1,
    )
)
