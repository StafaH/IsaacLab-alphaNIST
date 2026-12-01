#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-pose holding torque from a payload_static_poses run, using only the player's 100 Hz ROS state.

This is for runs without franka-interface's 1 kHz log (``--log 0``). For each hold it averages q over the last
2 s and takes the PD holding torque K (pose - q), and, if logged, the robot's own torque-sensor
estimate tau_ext_hat_filtered as an independent measurement. The approaches from above and below are averaged, so joint
stiction mostly cancels; half their difference is reported as the stiction band. Writes holds.npz (Q, T, band).

Usage: holds_from_player.py <run_dir> <profile.json>
"""

import json
import sys
from pathlib import Path

import numpy as np

K = np.array([600, 600, 600, 600, 250, 150, 50.0])


def main():
    run, meta = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    st = np.genfromtxt(run / "player/state.csv", delimiter=",", names=True)
    sent = np.genfromtxt(run / "player/sent.csv", delimiter=",", names=True)
    ts, q = st["t_wall"], np.stack([st[f"q_{i}"] for i in range(7)], 1)
    has_ext = "tau_ext_0" in st.dtype.names
    ext = np.stack([st[f"tau_ext_{i}"] for i in range(7)], 1) if has_ext else np.full_like(q, np.nan)
    tsend = sent["t_wall_send"]
    by_pose = {}
    for h in meta["holds"]:
        t0, t1 = tsend[h["end"] - 400], tsend[h["end"] - 1]  # last 2 s of the hold
        m = (ts >= t0) & (ts <= t1)
        pose = np.array(meta["poses"][h["pose"]])
        by_pose.setdefault(h["pose"], []).append((pose, K * (pose - q[m].mean(0)), m.sum(), ext[m].mean(0)))
    Q, T, B, E = [], [], [], []
    for k, v in sorted(by_pose.items()):
        if len(v) == 2 and min(x[2] for x in v) > 100:
            Q.append(v[0][0])
            T.append((v[0][1] + v[1][1]) / 2)
            B.append(np.abs(v[0][1] - v[1][1]) / 2)
            E.append((v[0][3] + v[1][3]) / 2)
    Q, T, B, E = map(np.array, (Q, T, B, E))
    np.savez(run / "holds.npz", Q=Q, T=T, band=B, tau_ext=E)
    print(f"{len(Q)} poses; holding torque rms {np.round(np.sqrt((T**2).mean(0)), 2)} N·m")
    print(f"stiction half-band (mean)      {np.round(B.mean(0), 2)} N·m")
    print(f"steady error rms               {np.round(np.sqrt((T**2).mean(0)) / K * 1000, 2)} mrad")
    if has_ext:
        print(f"tau_ext_hat (torque sensors) rms {np.round(np.sqrt((E**2).mean(0)), 2)} N·m")
        print(f"tau_ext_hat - holding, rms       {np.round(np.sqrt(((E - T) ** 2).mean(0)), 2)} N·m")
        if "m_load" in st.dtype.names:
            print(
                f"m_load {np.median(st['m_load']):.3f} kg, m_total {np.median(st['m_total']):.3f} kg (firmware model)"
            )


if __name__ == "__main__":
    main()
