#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write a 200 Hz profile that holds the arm still at varied poses, for fitting the unmodelled payload.

Each pose is approached twice, once from above and once from below every joint (OVERSHOOT rad), and held for
HOLD_S seconds. Averaging the two holds cancels most of the joint stiction. Moves are minimum-jerk at
<= SPEED rad/s. Every pose keeps WALL_MARGIN (moves at least 50 mm) from franka-interface's virtual walls and keeps the
fingertip above MIN_TIP_Z.

Usage: make_static_poses.py <out_dir> [--n 14] [--seed 0]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import walls  # noqa: E402

HZ = 200
SPEED = 0.3
HOLD_S = 3.0
OVERSHOOT = 0.04
WALL_MARGIN = 0.06
MIN_TIP_Z = 0.25
FINGERS = 0.03
# Sampling box around HOME (rad). Wide on the joints that move the wrist payload (J4..J7), modest on J1..J3.
LO = walls.HOME + np.array([-0.4, -0.5, -0.4, -0.6, -1.4, -0.6, -1.5])
HI = walls.HOME + np.array([0.4, 0.5, 0.4, 0.5, 1.4, 1.2, 1.5])


def ok(q):
    return walls.wall_clearance(q)[0] >= WALL_MARGIN and walls.fingertip_position(q)[2] >= MIN_TIP_Z


def minjerk(a, b):
    d = np.max(np.abs(b - a))
    n = max(2, int(np.ceil(max(1.0, 1.875 * d / SPEED) * HZ)))  # peak speed of min-jerk = 1.875 d / T
    s = np.linspace(0, 1, n + 1)[1:, None]
    return a + (b - a) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    cands = [q for q in rng.uniform(LO, HI, (6000, 7)) if ok(q) and ok(q + OVERSHOOT) and ok(q - OVERSHOOT)]
    # Greedy farthest-point selection in the wrist joints, starting from HOME.
    poses = [walls.HOME.copy()]
    w = np.array([0.5, 1, 0.5, 1, 1, 1, 1])
    while len(poses) < a.n:
        dmin = [min(np.linalg.norm((c - p) * w) for p in poses) for c in cands]
        poses.append(cands[int(np.argmax(dmin))])
    # Nearest-neighbour order to keep moves short.
    order, rest = [poses[0]], poses[1:]
    while rest:
        i = int(np.argmin([np.linalg.norm(r - order[-1]) for r in rest]))
        order.append(rest.pop(i))

    q, holds, cur = [walls.HOME[None]], [], walls.HOME.copy()
    for k, p in enumerate(order + [walls.HOME]):
        for sign in (+1, -1) if k < len(order) else (0,):
            via = p + sign * OVERSHOOT
            for tgt in (via, p) if sign else (p,):
                seg = minjerk(cur, tgt)
                if not all(ok(x) for x in seg[::5]):  # straight joint move grazes a wall: go through HOME
                    q.append(minjerk(cur, walls.HOME))
                    seg = minjerk(walls.HOME, tgt)
                q.append(seg)
                cur = tgt
            n0 = sum(len(s) for s in q)
            q.append(np.repeat(p[None], int(HOLD_S * HZ), 0))
            if sign:
                holds.append(
                    {"pose": k, "approach": "above" if sign > 0 else "below", "start": n0, "end": n0 + int(HOLD_S * HZ)}
                )
    q = np.concatenate(q)
    worst = min(walls.wall_clearance(x)[0] for x in q[::10])
    tip = min(walls.fingertip_position(x)[2] for x in q[::10])
    t = np.arange(len(q)) / HZ

    a.out_dir.mkdir(parents=True, exist_ok=True)
    name = "payload_static_poses"
    with open(a.out_dir / f"{name}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            ["time_s"] + [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
        )
        for ti, qi in zip(t, q):
            wr.writerow([f"{ti:.9f}"] + [f"{v:.9f}" for v in qi] + [FINGERS, FINGERS])
    meta = {
        "name": name,
        "hz": HZ,
        "duration_s": float(t[-1]),
        "poses": [p.tolist() for p in order],
        "holds": holds,
        "min_wall_clearance_m": float(worst),
        "min_fingertip_z_m": float(tip),
        "max_speed_rad_s": float(np.max(np.abs(np.diff(q, axis=0))) * HZ),
    }
    (a.out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
    spread = np.ptp(np.array(order), axis=0)
    print(f"{len(order)} poses, {len(holds)} holds, {t[-1]:.0f} s, max speed {meta['max_speed_rad_s']:.2f} rad/s")
    print(f"min wall clearance {worst * 1000:.0f} mm, min fingertip z {tip:.2f} m, joint spread {np.round(spread, 2)}")


if __name__ == "__main__":
    main()
