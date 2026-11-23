# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot configurations and identified controller dynamics for AlphaNIST.

Keep nominal models, dated calibrations and controller execution in separate
robot modules. Replay consumes their standard articulation and actuator configs;
USD assets own geometry and kinematics, not duplicate fitted parameter tables.
"""
