# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure complete recurrent PPO/BC updates and select a bounded environment count."""

import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pynvml

from .tasks import DEFAULT_TASK, TASKS, UNIFORM_TASKS, validate_recipe
from .train import DEFAULT_CURRICULUM

parser = argparse.ArgumentParser()
parser.add_argument("--bundle", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--recipe", choices=("bc", "ppo"), required=True)
parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
parser.add_argument("--gpu-uuid")
parser.add_argument("--sgs-kappa", type=float, default=DEFAULT_CURRICULUM["kappa"])
parser.add_argument("--sgs-eps", type=float, default=DEFAULT_CURRICULUM["eps"])
parser.add_argument("--checkpoint", type=Path, help="Teacher for fresh BC, or a training checkpoint to resume")
parser.add_argument("--counts", type=int, nargs="+")
parser.add_argument("--episode-steps", type=int, help="Diagnostic reset stress test only; requires --counts")
parser.add_argument("--probe-iterations", type=int, default=8)
parser.add_argument("--validation-iterations", type=int, default=64)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--initial-envs", type=int, default=128)
parser.add_argument("--max-increment", type=int, default=512)
args = parser.parse_args()
try:
    validate_recipe(args.task, args.recipe)
except ValueError as exc:
    parser.error(str(exc))
if args.episode_steps is not None and not args.counts:
    parser.error("Forced episode lengths are diagnostic only; use --counts and do not select a training count")
if not args.counts and args.validation_iterations < 64:
    parser.error("Training-count selection requires at least 64 validation updates with normal episode lengths")
args.output = args.output.resolve()
args.bundle = args.bundle.resolve()
bundle_manifest = json.loads((args.bundle / "manifest.json").read_text())
if "bundle_id" not in bundle_manifest:
    parser.error("Use a bundle created by alpha_nist_tools.prepare")
runtime_record = Path(sys.executable).parents[2] / "runtime.json"
if (
    not runtime_record.is_file()
    or json.loads(runtime_record.read_text())["manifest"]["bundle_id"] != bundle_manifest["bundle_id"]
):
    parser.error("Run calibration with the Python environment installed from this exact bundle")
os.environ["ISAACSIM_ASSET_ROOT"] = json.loads(runtime_record.read_text())["asset_root"]
if args.checkpoint:
    args.checkpoint = args.checkpoint.resolve()
if args.recipe == "bc" and args.checkpoint is None:
    parser.error("BC requires --checkpoint for its frozen teacher")
checkpoint_sha256 = None
if args.checkpoint:
    with args.checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
if any(count < 4 or count % 4 for count in (args.counts or [args.initial_envs])):
    parser.error("Environment counts must be positive multiples of four")
os.environ["PYTHONUNBUFFERED"] = "1"
args.output.mkdir(parents=True, exist_ok=False)
pynvml.nvmlInit()
if args.gpu_uuid:
    handle = pynvml.nvmlDeviceGetHandleByUUID(args.gpu_uuid)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
else:
    assert pynvml.nvmlDeviceGetCount() == 1, "Calibration requires exactly one allocated GPU."
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
target = 45_000_000_000
limit = min(47_000_000_000, pynvml.nvmlDeviceGetMemoryInfo(handle).total - 1_000_000_000)
results = []


def probe(count, iterations):
    tag = f"envs-{count}-iterations-{iterations}"
    command = [
        sys.executable,
        "-m",
        "alpha_nist_tools.train",
        "--sgs-kappa",
        str(args.sgs_kappa),
        "--sgs-eps",
        str(args.sgs_eps),
        "--task",
        args.task,
        "--agent",
        f"rsl_rl_{'dagger' if args.recipe == 'bc' else 'ppo'}_cfg_entry_point",
        "--num_envs",
        str(count),
        "--max_iterations",
        str(iterations),
        "--seed",
        str(args.seed),
        "--device",
        "cuda:0",
        "--visualizer",
        "none",
        "env.observations.vision.tokens.params.reference=" + str(args.bundle / "dino"),
        "agent.num_steps_per_env=32",
        "agent.algorithm.learning_rate=0.0001",
        f"agent.{'student' if args.recipe == 'bc' else 'actor'}.use_mixed_precision=true",
        "agent.logger=tensorboard",
        "agent.run_name=calibrate_oracle_" + args.recipe + "_" + tag,
    ]
    if args.checkpoint:
        command += ["--checkpoint", str(args.checkpoint)]
    if args.episode_steps is not None:
        command.append(f"env.episode_length_s={args.episode_steps * 0.04}")
    log_path = args.output / (tag + ".log")
    baseline = pynvml.nvmlDeviceGetMemoryInfo(handle).used
    peak = baseline
    stopped = False
    stop_time = None
    stop_reason = None
    peak_host_rss = 0
    minimum_host_available = psutil.virtual_memory().available
    last_sync = time.monotonic()
    start = time.monotonic()
    print("CALIBRATION_START", tag, flush=True)
    with log_path.open("w") as log, (args.output / (tag + "-memory.jsonl")).open("w", buffering=1) as trace:
        child = subprocess.Popen(command, cwd=args.output, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while child.poll() is None:
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle).used
            peak = max(peak, memory)
            available = psutil.virtual_memory().available
            try:
                process = psutil.Process(child.pid)
                rss = process.memory_info().rss + sum(p.memory_info().rss for p in process.children(recursive=True))
            except psutil.Error:
                rss = 0
            peak_host_rss = max(peak_host_rss, rss)
            minimum_host_available = min(minimum_host_available, available)
            trace.write(
                json.dumps(
                    {
                        "seconds": time.monotonic() - start,
                        "used_bytes": memory,
                        "host_rss_bytes": rss,
                        "host_available_bytes": available,
                    }
                )
                + "\n"
            )
            if time.monotonic() - last_sync > 2:
                os.fsync(trace.fileno())
                os.fsync(log.fileno())
                last_sync = time.monotonic()
            if not stopped and (memory > limit or available < 24 * 1024**3 or rss > 64 * 1024**3):
                stopped = True
                stop_reason = "gpu_memory" if memory > limit else "host_memory"
                os.killpg(child.pid, signal.SIGTERM)
                stop_time = time.monotonic()
            if stopped and time.monotonic() - stop_time > 10:
                os.killpg(child.pid, signal.SIGKILL)
            time.sleep(0.1)
    text = log_path.read_text(errors="replace")
    iterations_seen = len(re.findall(r"Learning iteration \d+/", text))
    fps = re.findall(r"Steps per second:\s*(\d+)", text)
    pattern = (
        r"Mean (?:behavior|oracle) loss:\s*(\S+)"
        if args.recipe == "bc"
        else r"Mean (?:value|surrogate|oracle) loss:\s*(\S+)"
    )
    losses = [float(value) for value in re.findall(pattern, text)]
    expected_losses = (2 if args.recipe == "bc" or args.task in UNIFORM_TASKS else 3) * iterations
    success = (
        child.returncode == 0
        and iterations_seen == iterations
        and len(losses) == expected_losses
        and all(map(math.isfinite, losses))
    )
    result = {
        "curriculum": {"kappa": args.sgs_kappa, "eps": args.sgs_eps},
        "task": args.task,
        "recipe": args.recipe,
        "num_envs": count,
        "iterations": iterations_seen,
        "episode_steps_override": args.episode_steps,
        "seed": args.seed,
        "checkpoint_sha256": checkpoint_sha256,
        "initialization": ("resume" if args.recipe == "ppo" else "teacher_or_resume") if args.checkpoint else "fresh",
        "command": command,
        "returncode": child.returncode,
        "success": success,
        "stop_reason": stop_reason,
        "peak_host_rss_gb": peak_host_rss / 1e9,
        "minimum_host_available_gb": minimum_host_available / 1e9,
        "peak_bytes": peak,
        "peak_gb": peak / 1e9,
        "finite_training_losses": len(losses) == expected_losses and all(map(math.isfinite, losses)),
        "baseline_bytes": baseline,
        "seconds": time.monotonic() - start,
        "gpu": pynvml.nvmlDeviceGetName(handle),
        "fps": [int(value) for value in fps],
        "log": log_path.name,
        "stopped_at_memory_limit": stopped,
    }
    results.append(result)
    (args.output / "measurements.json").write_text(json.dumps(results, indent=2) + "\n")
    print("CALIBRATION_RESULT", json.dumps(result), flush=True)
    if not success and not stopped and "out of memory" not in text.lower() and "failed to allocate" not in text.lower():
        print(text[-6000:], flush=True)
        raise RuntimeError("Calibration encountered a non-memory training failure.")
    return result


if args.counts:
    for count in args.counts:
        probe(count, args.probe_iterations)
    raise SystemExit(0)

count = args.initial_envs
upper = None
selected = None
for attempt in range(7):
    result = probe(count, args.probe_iterations)
    if result["success"] and 41_500_000_000 <= result["peak_bytes"] <= 43_500_000_000:
        selected = count
        break
    safe = [r for r in results if r["success"] and r["peak_bytes"] < target]
    if not result["success"] or result["peak_bytes"] > target:
        upper = min(upper or count, count)
    if len(safe) >= 2:
        low, high = sorted(safe, key=lambda r: r["num_envs"])[-2:]
        slope = (high["peak_bytes"] - low["peak_bytes"]) / (high["num_envs"] - low["num_envs"])
        estimate = high["num_envs"] + (42_500_000_000 - high["peak_bytes"]) / max(slope, 1)
        candidate = max(8, int(estimate) // 8 * 8)
    elif safe:
        candidate = count * 2
    else:
        candidate = max(8, count // 2 // 8 * 8)
    if upper is not None and candidate >= upper:
        lower = max((r["num_envs"] for r in safe), default=0)
        candidate = (lower + upper) // 2 // 8 * 8
    if candidate in {r["num_envs"] for r in results}:
        break
    count = min(candidate, count + args.max_increment)
if selected is None:
    safe = [r for r in results if r["success"] and r["peak_bytes"] <= target]
    if not safe:
        raise RuntimeError("No safe environment count found.")
    selected = max(safe, key=lambda r: r["num_envs"])["num_envs"]
# Reset patterns and allocator growth can expose a larger peak in a longer run.
# Back off and revalidate instead of approving a short-probe-only count.
for validation_attempt in range(5):
    validation = probe(selected, args.validation_iterations)
    if validation["success"] and validation["peak_bytes"] <= target - 1_500_000_000:
        break
    ratio = min(0.95, 42_500_000_000 / max(validation["peak_bytes"], 1) * 0.97)
    selected = max(8, int(selected * ratio) // 8 * 8)
else:
    raise RuntimeError("No environment count passed longer validation with distributed headroom.")
decision = {
    "curriculum": {"kappa": args.sgs_kappa, "eps": args.sgs_eps},
    "task": args.task,
    "recipe": args.recipe,
    "bundle_id": bundle_manifest["bundle_id"],
    "num_envs_per_gpu": selected,
    "target_bytes": target,
    "validation": validation,
    "units": "GB = 1e9 bytes; NVML total device memory includes physics, renderer, and PyTorch.",
    "precision": "bf16_amp",
    "rollout_steps": 32,
    "num_mini_batches": 4,
    "num_learning_epochs": 5,
    "training_iterations": 15000,
    "distributed_headroom_bytes": 1_500_000_000,
    "gpus": 8,
    "total_environments": 8 * selected,
}
(args.output / "selection.json").write_text(json.dumps(decision, indent=2) + "\n")
print("CALIBRATION_SELECTED", json.dumps(decision), flush=True)
