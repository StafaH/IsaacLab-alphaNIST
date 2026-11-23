# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SRL s002 calibrated Franka articulation and actuator parameters.

Replay consumes this standard robot configuration. Training keeps its existing
robot selection until the explicit libfranka actuator execution is integrated.
"""

from isaaclab.actuators import ImplicitActuatorCfg

from .franka_libfranka_actuator import FrankaLibfrankaActuatorCfg
from .franka_nominal_cfg import (
    FRANKA_ARM_DAMPING,
    FRANKA_ARM_JOINT_NAMES,
    FRANKA_ARM_STIFFNESS,
    FRANKA_PANDA_LIBFRANKA_CFG,
)

FRANKA_S002_SESSION = "franka_sysid_srl_2026-11-19_s002"

# Declare every calibrated actuator here so its settings can be read in one place.
FRANKA_CALIBRATED_ACTUATORS_CFG = {
    "panda_arm": FrankaLibfrankaActuatorCfg(
        joint_names_expr=["panda_joint[1-7]"],
        actuator_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0},
        actuator_velocity_limit={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
        joint_velocity_limit={"panda_joint[1-4]": 20.0, "panda_joint[5-7]": 25.0},
        stiffness=dict(zip(FRANKA_ARM_JOINT_NAMES, FRANKA_ARM_STIFFNESS, strict=True)),
        damping=dict(zip(FRANKA_ARM_JOINT_NAMES, FRANKA_ARM_DAMPING, strict=True)),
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
    "panda_hand": FrankaLibfrankaActuatorCfg(
        joint_names_expr=["panda_finger_joint1"],
        actuator_effort_limit=70.0,
        actuator_velocity_limit=0.2,
        joint_velocity_limit=2.0,
        stiffness=350.0,
        damping=175.0,
        armature=0.1,
        command_delay_s=0.24,
    ),
    "panda_finger2_passive": ImplicitActuatorCfg(
        joint_names_expr=["panda_finger_joint2"],
        joint_effort_limit=1.0,
        actuator_velocity_limit=0.2,
        joint_velocity_limit=2.0,
        stiffness=0.0,
        damping=0.0,
        armature=0.1,
    ),
}

FRANKA_PANDA_CALIBRATED_CFG = FRANKA_PANDA_LIBFRANKA_CFG.replace(actuators=FRANKA_CALIBRATED_ACTUATORS_CFG)
