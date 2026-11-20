# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SRL s002 fitted parameters for the wrist-equipped Franka libfranka replay.

The explicit controller in ``franka_libfranka_actuator`` consumes these parameters.
The calibrated plant uses the FMB D405 wrist USD from PR #28.
"""

from dataclasses import replace

from .franka_nominal_cfg import FRANKA_NOMINAL_REPLAY_CFG

FRANKA_S002_SESSION = "franka_sysid_srl_2026-11-19_s002"

# Columns are torque bias [N m], viscous friction [N m s/rad], smoothed Coulomb
# friction [N m], and reflected armature [kg m^2], in panda_joint1 through panda_joint7 order.
FRANKA_S002_CALIBRATED_CFG = replace(
    FRANKA_NOMINAL_REPLAY_CFG,
    arm_parameters=(
        (-0.19285404067316136, 0.39085372521814504, 0.2721329524113759, 0.6583392175746855),
        (-0.4645935916893311, 0.16531966416488653, 0.2943157908585088, 0.5963461556326097),
        (-0.11814128338315921, 0.4771275431696529, 0.27784547833639583, 0.4162968391180162),
        (0.5108358915207853, 0.2015108821625572, 0.2158102402022415, 0.5050318259621069),
        (0.09844706049717367, 0.25912638389227427, 0.3082790392577329, 0.22406083907714108),
        (0.91820120522208, 0.5266243106374094, 0.32317610901680727, 0.15831052456873743),
        (0.03510353151284207, 0.4943372662775683, 0.3457185136334978, 0.18888638469774283),
    ),
    gripper_delay_s=0.24,
)
