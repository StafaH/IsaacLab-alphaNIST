# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Foveation-strength conversion for the native camera tuner."""

import math


def foveation_cmf(strength: float, default_cmf: float = 0.0075) -> float:
    """Map preview strength to CMF: zero is uniform, one is the task default."""
    if not math.isfinite(strength) or not 0 <= strength <= 2:
        raise ValueError("Foveation strength must be between 0 and 2.")
    # A finite uniform limit keeps the existing analytic LUT inverse valid.
    # Its deviation from uniform angular sampling is within float32 rounding.
    if strength == 0:
        return 1e8
    return 0.5 / math.expm1(strength * math.log1p(0.5 / default_cmf))
