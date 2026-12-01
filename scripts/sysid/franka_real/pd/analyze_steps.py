#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Step-response metrics and a fitted single-joint model from step-test runs (joined_1khz.npz).

Metrics per step: overshoot, 10-90 % rise time, settling time (within 5 % of the step or 1 mrad), steady-state
error, peak speed, and the dominant ringing frequency.

Model, per joint, simulated at 1 kHz on the logged applied targets:

    tau = PD on the delayed target, then the torque clamp, 1000 N·m/s rate limit and 100 Hz filter of CONTROL_LAW.md
    I q'' = tau - f tanh(q' / 0.01) + b

K and D are the gains the run used. I (effective inertia, including the motor's reflected inertia), f (Coulomb
friction), b (offset) and delay are fitted. With I and delay known, the natural frequency and damping ratio follow:
wn = sqrt(K / I), zeta = D / (2 sqrt(K I)). predict() reuses the fit to simulate other gains.

Usage: analyze_steps.py <run_dir> [<run_dir> ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

DT = 1e-3


def load(run_dir):
    run_dir = Path(run_dir)
    z = np.load(run_dir / "joined_1khz.npz")
    meta = json.loads((run_dir / "player" / "run.json").read_text())
    j = int(np.argmax(np.ptp(z["q_target"], axis=0)))
    return z, meta, j


TAU_MAX = np.array([87.0, 87, 87, 87, 12, 12, 12])
RATE = 1000.0  # N·m/s, franka::limitRate
ALPHA = DT / (DT + 1 / (2 * np.pi * 100))  # libfranka 100 Hz first-order filter


def simulate(qt, q0, dq0, K, D, I, f, b, delay_steps, tau_max=87.0):
    """CONTROL_LAW.md torque path (PD, clamp, rate limit, 100 Hz filter), then the joint I q'' = tau - f - b."""
    n = len(qt)
    q, dq = np.empty(n), np.empty(n)
    q[0], dq[0] = q0, dq0
    tau_prev = K * (qt[0] - q0) - D * dq0
    for k in range(n - 1):
        tgt = qt[max(0, k - delay_steps)]
        tau = K * (tgt - q[k]) - D * dq[k]
        tau = min(max(tau, -tau_max), tau_max)
        tau = tau_prev + min(max(tau - tau_prev, -RATE * DT), RATE * DT)
        tau = ALPHA * tau + (1 - ALPHA) * tau_prev
        tau_prev = tau
        acc = (tau - f * np.tanh(dq[k] / 0.01) + b) / I
        dq[k + 1] = dq[k] + DT * acc
        q[k + 1] = q[k] + DT * dq[k + 1]
    return q


def fit_model(qt, q, dq, K, D, tau_max=87.0):
    best = None
    for delay in range(0, 9):
        def res(p):
            I, f, b = p
            out = simulate(qt, q[0], dq[0], K, D, I, f, b, delay, tau_max) - q
            return np.nan_to_num(out, nan=1.0, posinf=1.0, neginf=-1.0)
        r = least_squares(res, x0=[0.1, 0.3, 0.0], bounds=([5e-3, 0.0, -5.0], [10.0, 5.0, 5.0]))
        cost = np.sqrt(np.mean(r.fun**2))
        if best is None or cost < best[0]:
            best = (cost, delay, *r.x)
    cost, delay, I, f, b = best
    return {"I": I, "f": f, "b": b, "delay_ms": delay, "fit_rms_mrad": cost * 1e3,
            "wn_hz": np.sqrt(K / I) / (2 * np.pi), "zeta": D / (2 * np.sqrt(K * I))}


def step_metrics(t, qt, q, dq, edges):
    out = []
    for a, b in zip(edges, list(edges[1:]) + [len(q)]):
        q0, q1 = qt[a - 1], qt[a]
        step = q1 - q0
        if abs(step) < 5e-3:  # ignore sub-5 mrad target blips (e.g. a skipped first target)
            continue
        y = (q[a:b] - q0) / step
        tt = t[a:b] - t[a]
        i10, i90 = np.argmax(y >= 0.1), np.argmax(y >= 0.9)
        band = max(0.05, 0.001 / abs(step))
        outside = np.flatnonzero(np.abs(y - 1) > band)
        settle = tt[outside[-1]] if len(outside) else 0.0
        resid = y - np.convolve(y, np.ones(51) / 51, "same")
        F = np.abs(np.fft.rfft(resid[: min(len(y), 1000)] * np.hanning(min(len(y), 1000))))
        fr = np.fft.rfftfreq(min(len(y), 1000), DT)
        m = fr > 3
        out.append({
            "step_mrad": step * 1e3,
            "overshoot_pct": max(0.0, (y.max() - 1) * 100),
            "rise_ms": (tt[i90] - tt[i10]) * 1e3 if y.max() >= 0.9 else float("nan"),
            "settle_ms": settle * 1e3 if settle < tt[-1] - 0.05 else float("nan"),
            "ss_err_mrad": float((q1 - q[b - 200:b].mean()) * 1e3),
            "peak_speed": float(np.max(np.abs(dq[a:b]))),
            "ring_hz": float(fr[m][np.argmax(F[m])]),
            "ring_amp_mrad": float(np.std(resid[50:min(len(y), 600)]) * abs(step) * 1e3),
        })
    return out


def analyze(run_dir):
    z, meta, j = load(run_dir)
    K, D = meta["k_gains"][j], meta["d_gains"][j]
    qt, q, dq = z["q_target"][:, j], z["q"][:, j], z["dq"][:, j]
    t = np.arange(len(q)) * DT
    edges = np.flatnonzero(np.abs(np.diff(qt)) > 5e-3) + 1
    steps = step_metrics(t, qt, q, dq, edges)
    model = fit_model(qt[edges[0] - 200:], q[edges[0] - 200:], dq[edges[0] - 200:], K, D, TAU_MAX[j])
    sat = float(np.mean(np.abs(z["tau_sent"][:, j]) > (11.9 if j >= 4 else 86.9)))
    return {"run": str(run_dir), "joint": j + 1, "K": K, "D": D, "steps": steps, "model": model, "torque_saturated_frac": sat}


def fmt_settle(steps):
    v = [x["settle_ms"] for x in steps]
    n_never = sum(np.isnan(x) for x in v)
    if n_never == len(v):
        return "never (within 5 %)"
    return f"{np.nanmedian(v):.0f} ms" + (f" ({n_never}/{len(v)} never)" if n_never else "")


def main():
    for rd in sys.argv[1:]:
        r = analyze(rd)
        s = r["steps"]
        med = lambda k: np.nanmedian([x[k] for x in s])
        m = r["model"]
        print(f"J{r['joint']} K={r['K']:g} D={r['D']:g}: overshoot {med('overshoot_pct'):.1f}%, rise {med('rise_ms'):.0f} ms, "
              f"settle {fmt_settle(s)}, ss err {med('ss_err_mrad'):+.2f} mrad, peak {med('peak_speed'):.2f} rad/s, "
              f"ringing {med('ring_hz'):.0f} Hz / {med('ring_amp_mrad'):.2f} mrad, torque saturated {r['torque_saturated_frac']:.1%}")
        print(f"   model: I={m['I']:.4f} kg·m², f={m['f']:.2f} N·m, delay {m['delay_ms']} ms, wn {m['wn_hz']:.1f} Hz, "
              f"zeta {m['zeta']:.2f}, fit {m['fit_rms_mrad']:.2f} mrad")
        Path(rd, "step_analysis.json").write_text(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
