# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the AlphaNIST research recipe with explicit SGS curriculum settings."""

import argparse
import copy
import math

from .tasks import DEFAULT_TASK

DEFAULT_CURRICULUM = {"kappa": 0.25, "eps": 0.25}


def configure_curriculum(cfg, kappa, eps):
    """Set the existing sampler's sharpness and exploration floor."""
    if not math.isfinite(kappa) or not math.isfinite(eps) or kappa < 0 or eps <= 0:
        raise ValueError(
            "SGS sharpness must be finite and nonnegative; its exploration floor must be finite and positive"
        )
    sampling = cfg.events.reset_strategies.params["sampling"]
    if len(sampling.strategies) != 1:
        raise ValueError("The research recipe requires one SGS strategy")
    sampling.strategies[0].kappa = kappa
    sampling.eps = eps
    return cfg


def main():
    import gymnasium as gym

    from isaaclab_rl.entrypoints.backends.train_rsl_rl import run

    import isaaclab_tasks.contrib.nist.foveated  # noqa: F401
    from isaaclab_tasks.utils import load_cfg_from_registry

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--sgs-kappa", type=float, default=DEFAULT_CURRICULUM["kappa"])
    parser.add_argument("--sgs-eps", type=float, default=DEFAULT_CURRICULUM["eps"])
    settings, remaining = parser.parse_known_args()
    original = load_cfg_from_registry(settings.task, "env_cfg_entry_point")
    configure_curriculum(original, settings.sgs_kappa, settings.sgs_eps)
    gym.spec(settings.task).kwargs["env_cfg_entry_point"] = lambda: copy.deepcopy(original)
    run(["--task", settings.task, *remaining])


if __name__ == "__main__":
    main()
