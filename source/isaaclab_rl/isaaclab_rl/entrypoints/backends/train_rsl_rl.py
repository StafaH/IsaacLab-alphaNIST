# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL training backend of the unified reinforcement learning entrypoint."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import time
from datetime import datetime

import torch
import torch.distributed as dist
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation, report_activity
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.seed import configure_seed
from isaaclab.utils.string import list_intersection

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config, setup_preset_cli

from ...rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from ...utils.wandb import announce_new_run, is_wandb_checkpoint, resolve_wandb_checkpoint, resolve_wandb_entity
from ..common import (
    CHECKPOINT_SELECTORS,
    add_common_train_args,
    apply_env_overrides,
    apply_video_recording,
    close_env,
    create_isaaclab_env,
    dump_train_configs,
    enable_cameras_for_video,
    pre_launch_video_config,
    resolve_checkpoint_selector,
    scoped_torch_backend_flags,
    set_hydra_args,
    show_run_summary,
    startup_screen,
    wrap_sensor_capture,
    write_run_manifest,
)
from . import cli_args_rsl_rl as cli_args

logger = logging.getLogger(__name__)

# PLACEHOLDER: Extension template (do not remove this comment)
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401


def _resolve_heatmap_values(heatmaps: dict) -> dict[str, torch.Tensor]:
    """Resolve local values and globally reduce count-based heatmaps."""
    values = {}
    count_data = []
    packed_parts = []
    offset = 0
    for tag, data in heatmaps.items():
        if "numerator" not in data:
            values[tag] = data["values"]
            continue

        numerator = data["numerator"].detach().long().clone()
        denominator = data["denominator"].detach().long().clone()
        packed_parts.extend((numerator.flatten(), denominator.flatten()))
        count_data.append((tag, numerator.shape, denominator.shape, offset, numerator.numel(), denominator.numel()))
        offset += numerator.numel() + denominator.numel()

    if not packed_parts:
        return values

    packed = torch.cat(packed_parts)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(packed)

    for tag, numerator_shape, denominator_shape, start, numerator_size, denominator_size in count_data:
        numerator = packed[start : start + numerator_size].view(numerator_shape)
        denominator = packed[start + numerator_size : start + numerator_size + denominator_size].view(denominator_shape)
        ratio = numerator.float() / denominator.float()
        values[tag] = torch.where(denominator > 0, ratio, torch.nan)
    return values


def _runner_config(agent_cfg) -> dict:
    """Build the configuration passed to an RSL-RL runner."""
    cfg = agent_cfg.to_dict()
    if agent_cfg.logger == "wandb":
        cfg["logger"] = {
            "class_name": "isaaclab_rl.rsl_rl.wandb_writer:RslRlWandbLogWriter",
            "project_name": agent_cfg.wandb_project,
        }
    return cfg


class _HeatmapLogger:
    """Add environment heatmaps to an RSL-RL W&B logger."""

    _INTERVAL = 250

    def __init__(self, logger, env) -> None:
        self._logger = logger
        self._env = env

    def __getattr__(self, name: str):
        return getattr(self._logger, name)

    def init_logging_writer(self) -> None:
        """Initialize W&B and preserve RSL-RL's iteration-based logging."""
        self._logger.init_logging_writer()
        # RSL-RL checks this alias to avoid mixing elapsed seconds with W&B iteration steps.
        self._logger.logger_type = "WandbLogWriter"

    def log(self, *args, **kwargs) -> None:
        self._logger.log(*args, **kwargs)
        iteration = kwargs["it"] if "it" in kwargs else args[0]
        if iteration % self._INTERVAL:
            return

        heatmaps = self._env.unwrapped.extras.get("heatmap", {})
        if not heatmaps:
            return
        heatmap_values = _resolve_heatmap_values(heatmaps)
        if self._logger.writer is None:
            return

        import matplotlib.pyplot as plt
        import wandb

        images = {}
        for tag, data in heatmaps.items():
            values = heatmap_values[tag].detach().float().cpu()
            if values.ndim != 2:
                raise ValueError(f"Heatmap '{tag}' must be two-dimensional, got shape {tuple(values.shape)}.")
            x_labels, y_labels = data.get("x_labels"), data.get("y_labels")
            cell_labels = data.get("cell_labels")
            color_label = data.get("color_label", "Value")
            value_format = data.get("value_format", ".0%")
            rows, columns = values.shape
            size = data.get(
                "figure_size",
                (6.0, 5.0) if cell_labels is not None else (max(8.0, 0.7 * columns), max(4.0, 0.65 * rows)),
            )
            figure, axes = plt.subplots(figsize=size)
            color_map = plt.get_cmap(data.get("cmap", "RdYlGn")).with_extremes(bad="#d9d9d9")
            default_vmax = None if cell_labels is not None else 1.0
            image = axes.imshow(
                values.numpy(),
                cmap=color_map,
                vmin=data.get("vmin", 0.0),
                vmax=data.get("vmax", default_vmax),
                aspect=data.get("aspect", "equal" if cell_labels is not None else "auto"),
            )
            if x_labels is None:
                axes.set_xticks([])
            else:
                axes.set_xticks(range(columns), x_labels, rotation=60, ha="right", rotation_mode="anchor")
                axes.set_xlabel(data.get("x_label", "Assembly asset"))
            if y_labels is None:
                axes.set_yticks([])
            else:
                axes.set_yticks(range(rows), y_labels)
                axes.set_ylabel(data.get("y_label", "Reset label"))
            if cell_labels is not None:
                axes.set_title(data.get("title", tag))
            for row in range(rows):
                for column in range(columns):
                    value = values[row, column]
                    if cell_labels is not None:
                        label = cell_labels[row][column]
                    elif data.get("annotate_values", True):
                        label = format(float(value), value_format) if value.isfinite() else "—"
                    else:
                        continue
                    rgba = image.cmap(image.norm(float(value))) if value.isfinite() else color_map.get_bad()
                    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                    axes.text(
                        column,
                        row,
                        label,
                        color="black" if luminance > 0.5 else "white",
                        ha="center",
                        va="center",
                        fontsize=10 if cell_labels is not None else 6,
                    )
            colorbar = figure.colorbar(image, ax=axes, label=color_label)
            if data.get("colorbar_percent", False):
                from matplotlib.ticker import PercentFormatter

                colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
            figure.tight_layout(pad=0.3 if cell_labels is not None else 1.08)
            images[tag] = wandb.Image(figure)
            plt.close(figure)

        wandb.log(images, step=iteration)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse RSL-RL training arguments."""
    parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
    add_common_train_args(
        parser,
        agent_default="rsl_rl_cfg_entry_point",
        agent_help="Name of the RL agent configuration entry point.",
    )
    parser.add_argument(
        "--external_callback", default=None, help="Fully qualified path to an externally defined callback."
    )
    parser.add_argument(
        "--resume_optimizer_state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restore the policy optimizer; disable to keep a fresh optimizer and configured learning rate.",
    )
    cli_args.add_rsl_rl_args(parser)
    add_launcher_args(parser)
    remaining_args_env_registration = cli_args.register_external_tasks(argv)
    args_cli, remaining_args = setup_preset_cli(parser, argv)
    if remaining_args_env_registration is not None:
        _, remaining_args_env_registration = setup_preset_cli(parser, remaining_args_env_registration)
    enable_cameras_for_video(args_cli)
    set_hydra_args(list_intersection(remaining_args, remaining_args_env_registration))
    return args_cli


def _resolve_checkpoint(args_cli: argparse.Namespace, agent_cfg: RslRlBaseRunnerCfg, log_root_path: str) -> str | None:
    """Resolve the checkpoint to resume from, or None when training starts from scratch."""
    if args_cli.checkpoint and is_wandb_checkpoint(args_cli.checkpoint):
        return resolve_wandb_checkpoint(args_cli.checkpoint)
    if args_cli.checkpoint in CHECKPOINT_SELECTORS:
        return resolve_checkpoint_selector(
            log_root_path,
            args_cli.checkpoint,
            library="rsl_rl",
            task=args_cli.task,
            checkpoint_pattern=r"model_.*\.pt",
            metadata={"agent": args_cli.agent},
        )
    if args_cli.checkpoint and os.path.isdir(args_cli.checkpoint):
        return get_checkpoint_path(
            os.path.dirname(args_cli.checkpoint), os.path.basename(args_cli.checkpoint), agent_cfg.load_checkpoint
        )
    if args_cli.checkpoint:
        return retrieve_file_path(args_cli.checkpoint)
    if agent_cfg.class_name == "DistillationRunner":
        raise ValueError("Distillation training requires --checkpoint.")
    return None


def run(argv: list[str]) -> None:
    """Train an RSL-RL agent while restoring the caller's Torch backend settings."""
    args_cli = _parse_args(argv)
    with scoped_torch_backend_flags(
        cuda_matmul_allow_tf32=True,
        cudnn_allow_tf32=True,
        cudnn_deterministic=False,
        cudnn_benchmark=True,  # Reuse autotuned convolution algorithms for fixed input shapes.
    ):
        _run(args_cli)


def _run(args_cli: argparse.Namespace) -> None:
    """Execute RSL-RL training with parsed arguments."""
    with startup_screen(args_cli, num_stages=3) as screen:
        env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
        pre_launch_video_config(env_cfg, args_cli)
        screen.stage("Launching simulation")
        with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
            show_run_summary(screen, args_cli, env_cfg, library="rsl_rl", action="train")
            agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
            apply_env_overrides(args_cli, env_cfg)
            if args_cli.max_iterations is not None:
                agent_cfg.max_iterations = args_cli.max_iterations
            rank = int(os.getenv("RANK", "0")) if args_cli.distributed else None
            if rank is not None:
                agent_cfg.seed += rank
            env_cfg.seed = agent_cfg.seed

            log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
            logger.info(f"Logging experiment in directory: {log_root_path}")
            run_name = args_cli.run_timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            logger.info(f"Exact experiment name requested from command line: {run_name}")
            if agent_cfg.run_name:
                run_name += f"_{agent_cfg.run_name}"
            log_dir = os.path.join(log_root_path, run_name)
            # rank 0 writes its settings and videos where a single-GPU run does; other ranks use rank_<rank>/
            rank_dir = log_dir if rank in (None, 0) else os.path.join(log_dir, f"rank_{rank}")
            # All ranks share the run folder, so its manifest is written once.
            if rank in (None, 0):
                write_run_manifest(log_dir, library="rsl_rl", task=args_cli.task, metadata={"agent": args_cli.agent})

            resume_path = _resolve_checkpoint(args_cli, agent_cfg, log_root_path)
            env_cfg.log_dir = rank_dir
            apply_video_recording(env_cfg, rank_dir, args_cli)

            screen.stage("Creating environment")
            env = create_isaaclab_env(
                args_cli.task,
                env_cfg,
                args_cli,
                convert_marl_to_single_agent=isinstance(env_cfg, DirectMARLEnvCfg),
            )
            cleanup.callback(lambda: close_env(env))
            env = wrap_sensor_capture(env, rank_dir, args_cli)

            screen.stage("Preparing agent")
            start_time = time.time()
            report_activity("Wrapping environment")
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            report_activity(None)
            report_activity("Building policy")
            runner_cfg = _runner_config(agent_cfg)
            if agent_cfg.class_name == "OnPolicyRunner":
                runner = OnPolicyRunner(env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
            elif agent_cfg.class_name == "DistillationRunner":
                runner = DistillationRunner(env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
            else:
                raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
            report_activity(None)

            if agent_cfg.logger == "wandb":
                runner.logger = _HeatmapLogger(runner.logger, env)

            # configure_seed must run after runner construction so torch determinism does not disturb its initialization
            if args_cli.deterministic:
                configure_seed(env_cfg.seed, torch_deterministic=True)

            runner.add_git_repo_to_log(__file__)
            if resume_path is not None:
                logger.info(f"Loading model checkpoint from: {resume_path}")
                # map to this process's device; the checkpoint's tensors otherwise land on the GPU that saved them
                runner.load(
                    resume_path,
                    load_cfg=cli_args.checkpoint_load_cfg(
                        args_cli.resume_optimizer_state, runner_class=agent_cfg.class_name
                    ),
                    map_location=agent_cfg.device,
                )
            dump_train_configs(rank_dir, env_cfg, agent_cfg)

            if agent_cfg.logger == "wandb":
                announce_new_run(agent_cfg.wandb_project, resolve_wandb_entity())

            screen.close()
            with contextlib.suppress(KeyboardInterrupt):
                runner.learn(
                    num_learning_iterations=agent_cfg.max_iterations,
                    init_at_random_ep_len=agent_cfg.init_at_random_ep_len,
                )
                print(f"Training time: {round(time.time() - start_time, 2)} seconds")
                # the RL library creates the process group but never destroys it, which torch warns about at exit
                if dist.is_initialized():
                    dist.destroy_process_group()
