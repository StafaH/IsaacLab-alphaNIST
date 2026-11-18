# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Clone the exact dependency revisions without modifying existing checkouts."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads(Path(__file__).with_name("revisions.json").read_text())
    args.workspace.mkdir(parents=True, exist_ok=True)
    for name, spec in pins["repositories"].items():
        destination = args.workspace / name
        if destination.exists():
            current = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
            dirty = subprocess.check_output(["git", "-C", str(destination), "status", "--porcelain"], text=True).strip()
            if current != spec["commit"] or dirty:
                raise ValueError(
                    f"Existing {destination} must be clean and at {spec['commit']}; choose a new workspace"
                )
            continue
        subprocess.run(
            ["git", "clone", "--single-branch", "--branch", spec["branch"], spec["url"], str(destination)], check=True
        )
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", spec["commit"]], check=True)


if __name__ == "__main__":
    main()
