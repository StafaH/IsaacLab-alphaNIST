# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export offline joint-position references for AlphaNIST Franka system identification."""

import argparse
import csv
import json
import math
from collections.abc import Callable, Iterator
from pathlib import Path

JOINT_NAMES = (*(f"panda_joint{i}" for i in range(1, 8)), "panda_finger_joint1", "panda_finger_joint2")
# AlphaNIST nominal arm pose and a 60 mm nominal gripper opening.
HOME = (0.00871, -0.10368, -0.00794, -1.49139, -0.00083, 1.38774, 0.0, 0.030, 0.030)
ARM_LIMITS = (
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
)
BOUNDS = tuple((lo + 0.20, hi - 0.20) for lo, hi in ARM_LIMITS) + ((0.005, 0.035),) * 2
MAX_SPEED = (0.65,) * 7 + (0.04,) * 2
MAX_ACCEL = (3.0,) * 7 + (0.20,) * 2
LEAD = 1.0
FRICTION_SPEEDS = (0.03, 0.08, 0.16)
FRICTION_RAMP = 0.5
FRICTION_SPAN = 0.24
FRICTION_APPROACH = 2.0
Reference = Callable[[float], tuple[float, ...]]
Profile = tuple[str, str, str, float, Reference]


def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x**3 * (10 + x * (-15 + 6 * x))


def _fade(t: float, duration: float) -> float:
    return _smooth(t / 2) * _smooth((duration - t) / 2)


def _dwell(t: float, levels: tuple[float, ...], transition: float, hold: float) -> float:
    for start, end in zip(levels, levels[1:], strict=False):
        if t <= transition + hold:
            return start + (end - start) * _smooth(t / transition)
        t -= transition + hold
    return levels[-1]


def _single(joint: int, wave: Callable[[float], float]) -> Reference:
    def reference(t: float) -> tuple[float, ...]:
        q = list(HOME)
        q[joint] += wave(t)
        return tuple(q)

    return reference


def _coupled(
    amplitude: float, duration: float, joints: tuple[int, ...], frequencies: tuple[float, ...], phase: float
) -> Reference:
    def reference(t: float) -> tuple[float, ...]:
        q = list(HOME)
        for i, j in enumerate(joints):
            q[j] += amplitude * _fade(t, duration) * math.sin(math.tau * frequencies[i] * t + phase * i)
        return tuple(q)

    return reference


def _gripper(levels: tuple[float, ...], transition: float, hold: float) -> Reference:
    def reference(t: float) -> tuple[float, ...]:
        finger = _dwell(t, levels, transition, hold)
        return (*HOME[:7], finger, finger)

    return reference


def _profiles() -> Iterator[Profile]:
    for j in range(7):
        prefix = f"j{j + 1}"
        yield (
            "fit",
            f"{prefix}_slow_reversal",
            "Low-speed reversals",
            16.0,
            _single(j, lambda t: 0.16 * _fade(t, 16) * math.sin(math.tau * 0.125 * t)),
        )
        yield (
            "fit",
            f"{prefix}_chirp",
            "Frequency sweep from 0.25 to 2 Hz",
            18.0,
            _single(j, lambda t: 0.012 * _fade(t, 18) * math.sin(math.tau * (0.25 * t + 1.75 * t**2 / 36))),
        )
        yield (
            "fit",
            f"{prefix}_multisine",
            "Three excitation frequencies",
            16.0,
            _single(
                j,
                lambda t: (
                    _fade(t, 16)
                    * sum(a * math.sin(math.tau * f * t) for a, f in ((0.035, 0.30), (0.023, 0.60), (0.012, 1.10)))
                ),
            ),
        )
        yield (
            "fit",
            f"{prefix}_transient",
            "Smoothed position changes and settling",
            12.0,
            _single(j, lambda t: _dwell(t, (0, 0.045, -0.045, 0.025, 0), 0.5, 2.5)),
        )
        yield (
            "fit",
            f"{prefix}_gravity_hold",
            "Long dwells at different joint angles",
            18.0,
            _single(j, lambda t: _dwell(t, (0, 0.15, -0.15, 0), 1.5, 4.5)),
        )

    for j, k in ((0, 1), (1, 3), (3, 5), (4, 6)):
        yield (
            "fit",
            f"coupled_j{j + 1}_j{k + 1}",
            "Coupled arm dynamics",
            16.0,
            _coupled(0.07, 16, (j, k), (0.45, 0.65), 0.7),
        )
    yield (
        "fit",
        "arm_multiaxis",
        "Seven-joint excitation",
        18.0,
        _coupled(0.045, 18, tuple(range(7)), (0.27, 0.34, 0.41, 0.48, 0.55, 0.62, 0.69), 1.1),
    )
    yield (
        "fit",
        "gripper_slow",
        "Unloaded gripper cycles",
        12.0,
        _gripper((0.030, 0.010, 0.030, 0.010, 0.030), 1.0, 2.0),
    )
    yield (
        "fit",
        "gripper_small_changes",
        "Unloaded short gripper transients",
        8.0,
        _gripper((0.030, 0.024, 0.028, 0.022, 0.030), 0.6, 1.4),
    )

    for name, joints, freqs, phase in (
        ("shoulder_pair", (0, 1), (0.37, 0.72), 1.8),
        ("elbow_wrist", (3, 4, 5), (0.29, 0.57, 0.84), 0.9),
        ("wrist_pair", (5, 6), (0.41, 0.91), 2.4),
        ("diagonal", (0, 1, 3, 5), (0.32,) * 4, math.pi),
        ("all_joints", tuple(range(7)), (0.31, 0.38, 0.45, 0.52, 0.59, 0.66, 0.73), 2.1),
    ):
        yield "heldout", name, "Independent coupled motion", 16.0, _coupled(0.054, 16, joints, freqs, phase)
    yield (
        "heldout",
        "elbow_reversal",
        "Independent low-speed elbow reversal",
        16.0,
        _single(3, lambda t: 0.11 * _fade(t, 16) * math.sin(math.tau * 0.18 * t)),
    )
    yield (
        "heldout",
        "shoulder_hold",
        "Independent shoulder load dwell",
        16.0,
        _single(1, lambda t: _dwell(t, (0, -0.19, 0.08, 0), 1.5, 3.5)),
    )
    yield (
        "heldout",
        "gripper_variable_cycles",
        "Independent unloaded gripper strokes",
        10.0,
        _gripper((0.030, 0.016, 0.027, 0.012, 0.030), 1.0, 1.5),
    )


def _sample(reference: Reference, duration: float, hz: int) -> list[tuple[float, ...]]:
    rows = [reference(min(duration, max(0.0, i / hz - LEAD))) for i in range(round((duration + 2 * LEAD) * hz) + 1)]
    _validate(rows, hz, HOME)
    return rows


def _validate(rows: list[tuple[float, ...]], hz: int, start: tuple[float, ...]) -> None:
    if rows[0] != start or rows[-1] != start:
        raise ValueError("Profile must start and end at its reference pose.")
    for j, name in enumerate(JOINT_NAMES):
        q = [row[j] for row in rows]
        dq = [(b - a) * hz for a, b in zip(q, q[1:], strict=False)]
        ddq = [(b - a) * hz for a, b in zip(dq, dq[1:], strict=False)]
        lo, hi = BOUNDS[j]
        if not all(math.isfinite(v) and lo <= v <= hi for v in q):
            raise ValueError(f"{name} exceeds its position envelope.")
        if max(map(abs, dq)) > MAX_SPEED[j] or max(map(abs, ddq)) > MAX_ACCEL[j]:
            raise ValueError(f"{name} exceeds its speed or acceleration envelope.")


def _friction_sweep(t: float) -> float:
    """Cross the same angle interval in both directions at three steady speeds."""
    ramp, span = FRICTION_RAMP, FRICTION_SPAN
    for speed in FRICTION_SPEEDS:
        travel_time = span / speed + ramp
        if t < FRICTION_APPROACH:
            return -span / 2 * _smooth(t / FRICTION_APPROACH)
        t -= FRICTION_APPROACH
        for direction in (1, -1):
            if t < travel_time:
                ramp_time = min(t, travel_time - t)
                if ramp_time >= ramp:
                    distance = speed * (t - ramp / 2)
                else:
                    u = ramp_time / ramp
                    ramp_distance = speed * ramp * (u**3 - 0.5 * u**4)
                    distance = ramp_distance if t < ramp else span - ramp_distance
                return direction * (distance - span / 2)
            t -= travel_time
        if t < FRICTION_APPROACH:
            return -span / 2 * (1 - _smooth(t / FRICTION_APPROACH))
        t -= FRICTION_APPROACH
    return 0.0


def _additional_profiles(base, hz: int):
    """Generate supplemental profiles and annotate the existing payload reference."""
    from franka_tool_path import redundancy_paths

    for posture, shoulder in (("tucked", -0.40), ("reaching", 0.24)):
        start = (HOME[0], shoulder, *HOME[2:])
        for family in ("slow_reversal", "chirp"):
            source = base[f"j4_{family}"]
            rows = [(row[0], shoulder, *row[2:]) for row in source]
            _validate(rows, hz, start)
            yield (
                "fit",
                f"j4_{family}_{posture}",
                f"Matched J4 {family.replace('_', ' ')} in the {posture} posture",
                rows,
                {
                    "experiment": "posture_comparison",
                    "condition": posture,
                    "matched_reference": f"fit/j4_{family}.csv",
                    "recommended_repeats": 2,
                },
            )
    friction_duration = sum(
        2 * (FRICTION_APPROACH + FRICTION_SPAN / speed + FRICTION_RAMP) for speed in FRICTION_SPEEDS
    )
    for joint in range(7):
        rows = _sample(_single(joint, _friction_sweep), friction_duration, hz)
        yield (
            "fit",
            f"j{joint + 1}_friction_plateaus",
            "Bidirectional friction at matched angles and speeds",
            rows,
            {
                "experiment": "friction_plateaus",
                "plateau_speeds_rad_s": FRICTION_SPEEDS,
            },
        )
    for elbow_angle, path in redundancy_paths(HOME, BOUNDS, 12, hz):
        lead = [path[0]] * round(LEAD * hz)
        rows = lead + path + lead
        _validate(rows, hz, path[0])
        side = "negative" if elbow_angle < 0 else "positive"
        yield (
            "heldout",
            f"flange_path_j3_{side}",
            "Matched free-space flange path in a distinct elbow configuration",
            rows,
            {
                "experiment": "redundancy_validation",
                "condition": side,
                "fixed_j3_rad": elbow_angle,
                "tool_frame": "panda_link8",
                "flange_path_max_error_m": 1e-5,
                "flange_orientation_max_error_rad": 1e-5,
            },
        )


def main() -> None:
    """Generate validated command CSVs and a manifest in a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the exported profiles.")
    parser.add_argument("--hz", type=int, default=200, help="Reference sample rate from 100 to 1000 Hz.")
    parser.add_argument(
        "--include-additional", action="store_true", help="Include the supplemental Franka experiments."
    )
    args = parser.parse_args()
    if not 100 <= args.hz <= 1000:
        parser.error("--hz must be between 100 and 1000")
    if args.output.exists():
        parser.error("--output must be a new directory")
    profiles = [
        (split, name, purpose, _sample(reference, duration, args.hz), {})
        for split, name, purpose, duration, reference in _profiles()
    ]
    if args.include_additional:
        try:
            profiles.extend(_additional_profiles({name: rows for _, name, _, rows, _ in profiles}, args.hz))
        except ModuleNotFoundError as exc:
            if exc.name in {"numpy", "scipy"}:
                parser.error("--include-additional requires SciPy. Add --with scipy to the uv run command.")
            raise
    args.output.mkdir(parents=True, exist_ok=False)
    for split in ("fit", "heldout"):
        (args.output / split).mkdir()
    manifest = {
        "sample_hz": args.hz,
        "joint_names": JOINT_NAMES,
        "position_units": ("rad",) * 7 + ("m",) * 2,
        "start_position": HOME,
        "position_envelope": BOUNDS,
        "max_abs_velocity": MAX_SPEED,
        "max_abs_acceleration": MAX_ACCEL,
        "active_gripper_joint": "panda_finger_joint1",
        "profiles": [],
    }
    for split, name, purpose, rows, metadata in profiles:
        if args.include_additional:
            metadata = {"start_position": rows[0], **metadata}
            if name == "coupled_j2_j4":
                metadata.update(
                    experiment="payload_comparison",
                    capture_conditions=["empty_hand", "known_calibration_payload"],
                )
        path = Path(split, f"{name}.csv")
        with (args.output / path).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("time_s", *JOINT_NAMES))
            writer.writerows((f"{i / args.hz:.9f}", *(f"{q:.9f}" for q in row)) for i, row in enumerate(rows))
        manifest["profiles"].append(
            {
                "file": path.as_posix(),
                "split": split,
                "purpose": purpose,
                "duration_s": (len(rows) - 1) / args.hz,
                **metadata,
            }
        )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(profiles)} profiles to {args.output}")


if __name__ == "__main__":
    main()
