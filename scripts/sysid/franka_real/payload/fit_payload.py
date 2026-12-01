#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit the torque the Franka firmware does not compensate while the arm is still, and write a robot_extras.conf.

At rest, franka-interface's PD term holds whatever gravity the firmware model misses. The robot's own estimate
``tau_ext_hat_filtered`` measures the same torque from the link-side sensors, without joint friction. This
script averages it over every still segment (>= 0.3 s, |dq| < 3 mrad/s) of the given joined_1khz.npz files.
It then fits

    tau_j(q) = d/dq_j [ m g z(q, c) ] + b_j

where m is a point payload at c in the flange (panda_link8) frame and b_j is a constant torque per joint. m and
c go to libfranka's setLoad, and b goes to the controller as a torque feed-forward.

Usage: fit_payload.py <joined_1khz.npz or run dirs...> [--out robot_extras.conf]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import walls  # noqa: E402

G = 9.81
K = np.array([600, 600, 600, 600, 250, 150, 50.0])


def still_segments(path):
    z = np.load(path)
    still = np.all(np.abs(z["dq"]) < 0.003, axis=1)
    idx = np.flatnonzero(still)
    out = []
    for s in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if len(s) >= 300:
            m = s[100:]
            q = z["q"][m].mean(0)
            out.append((q, z["tau_ext_hat_filtered"][m].mean(0), (K * (z["q_target"][m] - z["q"][m])).mean(0)))
    return out


def regressor(q, h=1e-6):
    """7x4: torque per unit (m, m*cx, m*cy, m*cz)."""

    def f(x):
        T = walls.link_frames(x)[7]
        return np.r_[T[2, 3], T[2, :3]]

    f0, A = f(q), np.zeros((7, 4))
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = h
        A[i] = (f(q + dq) - f0) / h
    return G * A


def fit(Q, T):
    M, y = [], []
    for q, t in zip(Q, T):
        A = regressor(q)
        for j in range(7):
            M.append(np.r_[A[j], np.eye(7)[j]])
            y.append(t[j])
    M, y = np.array(M), np.array(y)
    th = np.linalg.lstsq(M, y, rcond=None)[0]
    r = (y - M @ th).reshape(-1, 7)
    return th, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    files = [p / "joined_1khz.npz" if p.is_dir() else p for p in a.inputs]
    segs = [s for f in files if f.exists() for s in still_segments(f)]
    keep = []
    for s in segs:  # one sample per distinct pose
        if all(np.linalg.norm(s[0] - k[0]) > 0.02 for k in keep):
            keep.append(s)
    Q = np.array([s[0] for s in keep])
    T = np.array([s[1] for s in keep])
    P = np.array([s[2] for s in keep])
    if len(Q) < 8:
        sys.exit(f"only {len(Q)} distinct still poses; need >= 8")
    th, r = fit(Q, T)
    m, c, b = th[0], th[1:4] / th[0], th[4:]
    print(f"{len(segs)} still segments, {len(Q)} distinct poses from {len(files)} files")
    print(f"tau_ext at rest, rms per joint [N·m]:  {np.round(np.sqrt((T**2).mean(0)), 2)}")
    print(f"PD holding torque K*(q_t-q), rms:       {np.round(np.sqrt((P**2).mean(0)), 2)}")
    print(f"fit: m = {m:.3f} kg, c = {np.round(c * 1000, 1)} mm (flange frame)")
    print(f"     bias = {np.round(b, 3)} N·m")
    print(f"residual rms per joint [N·m]:           {np.round(np.sqrt((r**2).mean(0)), 2)}")
    print(f"=> steady error left at K: {np.round(np.sqrt((r**2).mean(0)) / K * 1000, 2)} mrad")
    if a.out:
        a.out.write_text(
            "# franka-interface extras, fitted by fit_payload.py from "
            + ", ".join(str(f) for f in files[:3])
            + (" ..." if len(files) > 3 else "")
            + "\n# Point load in the flange frame (libfranka setLoad). Inertia: the measured mount (does not affect"
            " static gravity).\n"
            f"load_mass {m:.4f}\nload_com {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\nload_inertia 1.8e-3 0 0 0 5e-5 0 0 0 1.8e-3\n"
            "# Constant torque added to every joint-impedance command [N·m]\n"
            "torque_bias " + " ".join(f"{v:.4f}" for v in b) + "\n"
        )
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
