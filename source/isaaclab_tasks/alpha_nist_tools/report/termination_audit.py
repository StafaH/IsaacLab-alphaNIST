# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluation-only termination masking and paired, per-start success statistics.

All original terms still run. Their values remain available to rewards and
bookkeeping; only the aggregate reset signal changes for timeout-only capture.
"""

from __future__ import annotations

import math

import torch


def finite_json(value):
    """Represent invalid measurements explicitly, without non-standard JSON NaN."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    return value


class TerminationAudit:
    def __init__(self, manager, cases, active, measure, step, mode="fixed"):
        if mode not in ("fixed", "training"):
            raise ValueError(f"Unknown episode mode: {mode}")
        self.manager, self.cases, self.active = manager, cases, active
        self.measure, self.step, self.mode = measure, step, mode
        self.original_compute = manager.compute
        self.hard_stops = set()

    def compute(self):
        original_done = self.original_compute()
        names = self.manager.active_terms
        flags = torch.stack([self.manager.get_term(n) for n in names], dim=1).cpu().tolist()
        measurements = self.measure()
        self.hard_stops = set()
        for i, case in enumerate(self.cases):
            if not self.active[i]:
                continue
            reasons = [n for n, on in zip(names, flags[i]) if on]
            row = finite_json(dict(step=self.step(), reasons=reasons, **measurements[i]))
            case["trace"].append(row)
            if reasons and "first_training_termination" not in case:
                case["first_training_termination"] = row.copy()
                # Preserve the original evaluator's success-priority score, while
                # retaining *all* simultaneous failure flags in the event.
                case["outcome"] = "success" if row["success"] else ", ".join(reasons)
            if "assembly_contact_force" in reasons and "first_excessive_contact_step" not in case:
                case["first_excessive_contact_step"] = self.step()
            if "solver_reset_required" in reasons:
                self.hard_stops.add(i)
        if self.mode == "fixed":
            # These public properties return the manager's mutable aggregate buffers.
            # Keep every per-term result intact, including success/abnormal rewards.
            self.manager.terminated.zero_()
            if "solver_reset_required" in names:
                self.manager.terminated.copy_(self.manager.get_term("solver_reset_required"))
            return self.manager.dones
        return original_done

    def install(self):
        self.manager.compute = self.compute

    def restore(self):
        self.manager.compute = self.original_compute


def summarize_case(case, *, step_dt, horizon_steps, hold_seconds=1.0):
    """Score the same uninterrupted trial at the training and timeout boundaries.

    Success is evaluated after actions (step zero is described but not scored).
    A sustained success means consecutive successful control samples spanning
    at least hold_seconds; final success requires reaching the requested horizon.
    """
    trace = case["trace"]
    first = case.get("first_training_termination")
    first_step = first["step"] if first else None
    success_steps = [r["step"] for r in trace if r["success"] and "solver_reset_required" not in r["reasons"]]
    longest, run_start, previous = 0.0, None, None
    for row in trace:
        if row["step"] not in success_steps:
            run_start = previous = None
            continue
        if previous is None or row["step"] != previous + 1:
            run_start = row["step"]
        longest = max(longest, (row["step"] - run_start) * step_dt)
        previous = row["step"]
    train_success = bool(first and first["success"])
    failure_reasons = {"abnormal", "assembly_contact_force", "oob", "solver_reset_required"}
    contact_step = case.get("first_excessive_contact_step")
    last = trace[-1] if trace else {}
    complete = case["terminal_step"] == horizon_steps and case.get("capture_end_reason") != "solver_reset_required"
    case["scores"] = {
        "training_success": train_success,
        "training_success_without_failure": train_success and not (failure_reasons & set(first["reasons"])),
        "timeout_any_success": bool(success_steps),
        "timeout_sustained_success": longest + 1e-9 >= hold_seconds,
        "timeout_final_success": bool(complete and last.get("success")),
        "recovered_after_training_failure": bool(
            first and not train_success and any(s > first_step for s in success_steps)
        ),
        "success_before_excessive_contact": any(contact_step is None or s < contact_step for s in success_steps),
        "first_success_step": success_steps[0] if success_steps else None,
        "longest_success_seconds": longest,
        "completed_horizon": complete,
        "solver_hard_stop": case.get("capture_end_reason") == "solver_reset_required",
    }
    case.setdefault("outcome", "recording horizon")


def summarize(cases, *, step_dt, horizon_steps, hold_seconds=1.0):
    for case in cases:
        summarize_case(case, step_dt=step_dt, horizon_steps=horizon_steps, hold_seconds=hold_seconds)
    metrics = [k for k, v in cases[0]["scores"].items() if isinstance(v, bool)]

    def group(selected):
        return {"episodes": len(selected), **{k: sum(c["scores"][k] for c in selected) for k in metrics}}

    return {
        "protocol": "paired per-initial-state; normal first termination vs uninterrupted timeout-only trajectory",
        "step_dt": step_dt,
        "horizon_steps": horizon_steps,
        "hold_seconds": hold_seconds,
        "sustained_definition": "consecutive success samples spanning at least hold_seconds",
        "overall": group(cases),
        "initially_unassembled": group([c for c in cases if not c["initial_success"]]),
        "by_reset": {r: group([c for c in cases if c["reset"] == r]) for r in dict.fromkeys(c["reset"] for c in cases)},
        "by_task": {
            t: group([c for c in cases if c["variant"] == t]) for t in dict.fromkeys(c["variant"] for c in cases)
        },
    }


def main():
    """Recompute statistics from an immutable capture, without simulation."""
    import argparse
    import gzip
    import hashlib
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; keep previous acquisitions immutable")
    evaluation = json.loads((args.capture / "evaluation.json").read_text())
    data = (args.capture / evaluation["trace_file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != evaluation["trace_sha256"]:
        raise ValueError("Diagnostic trace checksum mismatch")
    traces = json.loads(gzip.decompress(data))
    cases = [{**case, "trace": traces[case["id"]]} for case in evaluation["cases"]]
    result = summarize(cases, step_dt=evaluation["step_dt"], horizon_steps=evaluation["horizon_steps"])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["overall"]))


if __name__ == "__main__":
    main()
