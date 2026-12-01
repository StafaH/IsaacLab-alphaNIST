#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write one 200 Hz step-response profile per joint for PD tuning (run with player.py --step-test).

Each profile holds HOME, then steps one joint's target by +STEP, 0, -STEP, 0 (HOLD_S each), CYCLES times. All
other joints stay at HOME. Every target keeps at least 100 mm from franka-interface's virtual walls.

Usage: make_step_profiles.py <out_dir> [--step 0.03] [--hold 1.5] [--cycles 2]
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
FINGERS = 0.03


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--step", type=float, default=0.03)
    ap.add_argument("--hold", type=float, default=1.5)
    ap.add_argument("--cycles", type=int, default=2)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    n = int(a.hold * HZ)
    meta = {"hz": HZ, "step_rad": a.step, "hold_s": a.hold, "cycles": a.cycles, "base": walls.HOME.tolist(), "profiles": {}}
    for j in range(7):
        offsets = [0.0] + [a.step, 0.0, -a.step, 0.0] * a.cycles
        q, edges = [], []
        for k, off in enumerate(offsets):
            x = walls.HOME.copy()
            x[j] += off
            if walls.wall_clearance(x)[0] < 0.10:
                raise SystemExit(f"J{j + 1} {off:+.3f} rad is within 100 mm of a wall")
            if k:
                edges.append(len(q))
            q.extend([x] * (n if k else HZ))  # 1 s lead-in at HOME
        q = np.array(q)
        t = np.arange(len(q)) / HZ
        name = f"step_j{j + 1}"
        with open(a.out_dir / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s"] + [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"])
            for ti, qi in zip(t, q):
                w.writerow([f"{ti:.9f}"] + [f"{v:.9f}" for v in qi] + [FINGERS, FINGERS])
        meta["profiles"][name] = {"joint": j, "edges": edges, "duration_s": float(t[-1])}
    (a.out_dir / "steps.json").write_text(json.dumps(meta, indent=1))
    print(f"7 profiles, {meta['profiles']['step_j1']['duration_s']:.1f} s each, step {a.step} rad")


if __name__ == "__main__":
    main()
