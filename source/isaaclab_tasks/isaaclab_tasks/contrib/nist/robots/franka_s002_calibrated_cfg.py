# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SRL s002 calibrated Franka articulation and actuator parameters.

Replay consumes this standard robot configuration. Training keeps its existing
robot selection until the explicit libfranka actuator execution is integrated.
"""

from .franka_nominal_cfg import FRANKA_PANDA_LIBFRANKA_CFG

FRANKA_S002_SESSION = "franka_sysid_srl_2026-11-19_s002"

FRANKA_CALIBRATED_ACTUATORS_CFG = {
    **FRANKA_PANDA_LIBFRANKA_CFG.actuators,
    "panda_arm": FRANKA_PANDA_LIBFRANKA_CFG.actuators["panda_arm"].replace(
        armature={
            "panda_joint1": 0.6583392175746855,
            "panda_joint2": 0.5963461556326097,
            "panda_joint3": 0.4162968391180162,
            "panda_joint4": 0.5050318259621069,
            "panda_joint5": 0.22406083907714108,
            "panda_joint6": 0.15831052456873743,
            "panda_joint7": 0.18888638469774283,
        },
        torque_bias={
            "panda_joint1": -0.19285404067316136,
            "panda_joint2": -0.4645935916893311,
            "panda_joint3": -0.11814128338315921,
            "panda_joint4": 0.5108358915207853,
            "panda_joint5": 0.09844706049717367,
            "panda_joint6": 0.91820120522208,
            "panda_joint7": 0.03510353151284207,
        },
        viscous_friction={
            "panda_joint1": 0.39085372521814504,
            "panda_joint2": 0.16531966416488653,
            "panda_joint3": 0.4771275431696529,
            "panda_joint4": 0.2015108821625572,
            "panda_joint5": 0.25912638389227427,
            "panda_joint6": 0.5266243106374094,
            "panda_joint7": 0.4943372662775683,
        },
        coulomb_friction={
            "panda_joint1": 0.2721329524113759,
            "panda_joint2": 0.2943157908585088,
            "panda_joint3": 0.27784547833639583,
            "panda_joint4": 0.2158102402022415,
            "panda_joint5": 0.3082790392577329,
            "panda_joint6": 0.32317610901680727,
            "panda_joint7": 0.3457185136334978,
        },
    ),
    "panda_hand": FRANKA_PANDA_LIBFRANKA_CFG.actuators["panda_hand"].replace(command_delay_s=0.24),
}

FRANKA_PANDA_CALIBRATED_CFG = FRANKA_PANDA_LIBFRANKA_CFG.replace(actuators=FRANKA_CALIBRATED_ACTUATORS_CFG)
