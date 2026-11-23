# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rizon4s/GN01 articulation and nominal SRL plant for AlphaNIST.

The packaged assembly has robot 063867's kinematic calibration. Nominal here
refers to joint dynamics; the identified 063459 dynamics live in the dated fit.
"""

from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from isaaclab_assets.robots.flexiv import FLEXIV_RIZON4S_GRAV_GRIPPER_CFG

from .flexiv_srl_actuator import FlexivSrlActuatorCfg

FLEXIV_ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
FLEXIV_DEFAULT_STATE_CFG = ArticulationCfg.InitialStateCfg(
    joint_pos={
        "joint1": 0.6558923125267029,
        "joint2": -0.5541404485702515,
        "joint3": -0.9327046871185303,
        "joint4": 1.892462968826294,
        "joint5": 0.542621910572052,
        "joint6": 0.6192409992218018,
        "joint7": 1.0405675172805786,
    },
)

FLEXIV_RIZON4S_GN01_CFG = FLEXIV_RIZON4S_GRAV_GRIPPER_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=FLEXIV_RIZON4S_GRAV_GRIPPER_CFG.spawn.replace(
        usd_path=str(Path(__file__).parents[1] / "assets/Flexiv/rizon4s_gn01.usda"),
    ),
    init_state=FLEXIV_DEFAULT_STATE_CFG,
)

# External SRL supplies the arm effort. Preserve the USD's gripper drives rather
# than borrowing joint gains from the generic implicit-control robot above.
FLEXIV_SRL_ACTUATORS_CFG = {
    "arm": FlexivSrlActuatorCfg(
        joint_names_expr=["joint[1-7]"],
        stiffness=0.0,
        damping=0.0,
        armature=0.0,
        viscous_friction=0.0,
        load_reference=FLEXIV_DEFAULT_STATE_CFG.joint_pos,
    ),
    "gripper": ImplicitActuatorCfg(joint_names_expr=["(?!joint[1-7]$).*"], stiffness=None, damping=None),
}

FLEXIV_RIZON4S_SRL_CFG = FLEXIV_RIZON4S_GN01_CFG.replace(actuators=FLEXIV_SRL_ACTUATORS_CFG)
