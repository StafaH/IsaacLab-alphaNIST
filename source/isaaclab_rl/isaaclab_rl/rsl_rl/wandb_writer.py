# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL W&B initialization compatible with current SDK releases."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import wandb
from rsl_rl.utils.wandb_log_writer import WandbLogWriter
from torch.utils.tensorboard import SummaryWriter


class RslRlWandbLogWriter(WandbLogWriter):
    """Retain RSL-RL's logging contract without the deprecated W&B ``start_method`` setting."""

    def __init__(self, log_dir: str, project_name: str) -> None:
        """Initialize TensorBoard and W&B using the SDK's default service startup."""
        SummaryWriter.__init__(self, log_dir, flush_secs=10)
        try:
            wandb.init(
                project=project_name,
                entity=os.environ.get("WANDB_ENTITY") or os.environ.get("WANDB_USERNAME"),
                name=Path(log_dir).name,
                config={"log_dir": log_dir},
            )
        except Exception:
            self.close()
            raise
        self.logged_videos: set[str] = set()

    def store_config(self, env_cfg: dict | object, train_cfg: dict) -> None:
        """Record current settings, including changed budgets and paths when resuming a run."""
        if isinstance(env_cfg, dict):
            env_config = env_cfg
        elif hasattr(env_cfg, "to_dict"):
            env_config = env_cfg.to_dict()
        else:
            env_config = asdict(env_cfg)
        wandb.config.update({"train_cfg": train_cfg, "env_cfg": env_config}, allow_val_change=True)
