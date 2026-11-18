# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Download a selected run's saved checkpoint and its logged actor configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import wandb
import yaml

from alpha_nist_tools.tasks import DEFAULT_TASK, TASKS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="entity/project/run_id")
    parser.add_argument("--iteration", type=int, help="Default: latest saved model uploaded to W&B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run = wandb.Api(timeout=60).run(args.run)
    checkpoints = {
        int(match[1]): file
        for file in run.files()
        if (match := re.fullmatch(r"model_(\d+)\.pt", file.name)) and file.size > 0
    }
    iteration = max(checkpoints) if args.iteration is None else args.iteration
    remote = checkpoints[iteration]
    remote.download(root=str(args.output), exist_ok=False).close()
    checkpoint = args.output / remote.name
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    action_count = 10 if args.task == DEFAULT_TASK else 8
    if state["iter"] != iteration or state["actor_state_dict"]["distribution.std_param"].numel() != action_count:
        raise ValueError(f"Expected the selected iteration with {action_count} actions for {args.task}")
    (args.output / "params").mkdir()
    for name, key in (("agent", "train_cfg"), ("env", "env_cfg")):
        (args.output / "params" / (name + ".yaml")).write_text(yaml.safe_dump(run.config[key]))
    acquisition = {
        "run": args.run,
        "display_name": run.name,
        "url": run.url,
        "task": args.task,
        "action_count": action_count,
        "run_state": run.state,
        "file": remote.name,
        "iteration": iteration,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    (args.output / "acquisition.json").write_text(json.dumps(acquisition, indent=2) + "\n")
    print(checkpoint.resolve())


if __name__ == "__main__":
    main()
