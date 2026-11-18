# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read logged fields without reconstructing unrelated simulator configuration objects."""

from pathlib import Path

import yaml


def load_saved_field(path, *keys):
    """Construct only the requested YAML subtree (other fields may contain NumPy tags)."""
    loader = yaml.FullLoader(Path(path).read_text())
    try:
        node = loader.get_single_node()
        for key in keys:
            node = next(value for name, value in node.value if name.value == key)
        return loader.construct_object(node, deep=True)
    finally:
        loader.dispose()
