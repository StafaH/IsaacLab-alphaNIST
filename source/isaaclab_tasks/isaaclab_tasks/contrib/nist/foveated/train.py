# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Invoke Isaac Lab's native training entrypoint with AlphaNIST registered.

Example: python -m isaaclab_tasks.contrib.nist.foveated.train --num_envs 128 --max_iterations 2
"""

import sys


def main():
    from isaaclab_rl.entrypoints.backends.train_rsl_rl import run

    import isaaclab_tasks.contrib.nist.foveated  # noqa: F401

    args = sys.argv[1:]
    if not any(arg == "--task" or arg.startswith("--task=") for arg in args):
        args = ["--task", "IsaacEye-AlphaNIST-Foveated-Franka", *args]
    run(args)


if __name__ == "__main__":
    main()
