# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Explicit task identity shared by calibration, launch, and playback."""

DEFAULT_TASK = "IsaacEye-AlphaNIST-Foveated-Franka"
UNIFORM_TASKS = (
    "IsaacEye-AlphaNIST-UniformScene-Franka",
    "IsaacEye-AlphaNIST-UniformWristScene-Franka",
)
TASKS = (DEFAULT_TASK, *UNIFORM_TASKS)


def validate_recipe(task, recipe):
    if task not in TASKS:
        raise ValueError(f"Unknown AlphaNIST task: {task}")
    if task in UNIFORM_TASKS and recipe != "ppo":
        raise ValueError("Uniform camera baselines currently support PPO only")


def validate_calibration(calibration, *, task, recipe, bundle_id, num_envs, curriculum=None, checkpoint_sha256=None):
    """Reject reuse of a memory calibration for another sensor setup or source tree."""
    if calibration["validation"].get("episode_steps_override") is not None:
        raise ValueError("Forced-episode stress probes cannot select a training environment count")
    if calibration["validation"].get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Calibration must match the initialization checkpoint")
    if curriculum is not None and calibration.get("curriculum") != curriculum:
        raise ValueError("Calibration must match the SGS curriculum")
    if (
        calibration.get("task", DEFAULT_TASK) != task
        or calibration["recipe"] != recipe
        or calibration["bundle_id"] != bundle_id
        or calibration["num_envs_per_gpu"] != num_envs
        or not calibration["validation"]["success"]
        or calibration["validation"]["peak_bytes"] > calibration["target_bytes"]
    ):
        raise ValueError("Calibration must match task, bundle, recipe and environment count and pass its memory target")
