# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""W&B SDK compatibility and rank-zero environment heatmaps for RSL-RL."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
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


class RslRlWandbLogger:
    """Extend the runner's logger with rank-zero, local environment heatmaps every 250 iterations."""

    def __init__(self, logger, env) -> None:
        self._logger = logger
        self._extras = env.unwrapped.extras

    def __getattr__(self, name: str):
        return getattr(self._logger, name)

    def init_logging_writer(self) -> None:
        """Initialize the writer and keep RSL-RL's scalar steps in training iterations."""
        self._logger.init_logging_writer()
        # RSL-RL uses this name to suppress elapsed-seconds steps for W&B.
        self._logger.logger_type = "WandbLogWriter"

    def log(self, it: int, *args, **kwargs) -> None:
        """Log runner metrics and render the environment's local heatmaps on the logging rank."""
        self._logger.log(it, *args, **kwargs)
        if self._logger.writer is None or it % 250:
            return

        images = {}
        for tag, data in self._extras.get("heatmap", {}).items():
            values = data["values"].detach().float().cpu()
            if values.ndim != 2:
                raise ValueError(f"Heatmap '{tag}' must be two-dimensional, got shape {tuple(values.shape)}.")
            rows, columns = values.shape
            figure, axes = plt.subplots(figsize=(max(8.0, 0.7 * columns), max(4.0, 0.65 * rows)))
            try:
                color_map = plt.get_cmap("RdYlGn").with_extremes(bad="#d9d9d9")
                image = axes.imshow(values.numpy(), cmap=color_map, vmin=0.0, vmax=data.get("vmax", 1.0), aspect="auto")
                axes.set_xticks(range(columns), data["x_labels"], rotation=60, ha="right", rotation_mode="anchor")
                axes.set_yticks(range(rows), data["y_labels"])
                axes.set_xlabel("Assembly asset")
                axes.set_ylabel("Reset label")
                value_format = data.get("value_format", ".0%")
                for row in range(rows):
                    for column in range(columns):
                        value = float(values[row, column])
                        label = format(value, value_format) if values[row, column].isfinite() else "—"
                        rgba = image.cmap(image.norm(value))
                        luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                        color = "black" if luminance > 0.5 else "white"
                        axes.text(column, row, label, color=color, ha="center", va="center", fontsize=6)
                figure.colorbar(image, ax=axes, label=data["color_label"])
                figure.tight_layout()
                images[tag] = wandb.Image(figure)
            finally:
                plt.close(figure)
        if images:
            wandb.log(images, step=it)
