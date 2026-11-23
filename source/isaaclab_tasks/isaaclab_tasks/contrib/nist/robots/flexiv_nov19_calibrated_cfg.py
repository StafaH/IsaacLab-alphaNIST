# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""November 19 dynamics fit on Rizon4s-063459, transferred to the 063867 assembly.

Transfer accuracy remains unvalidated. These effective residual loads assume
firmware gravity/friction compensation; they are not SRL controller gains.
"""

from isaaclab.actuators import ImplicitActuatorCfg

from .flexiv_nominal_cfg import FLEXIV_DEFAULT_STATE_CFG, FLEXIV_RIZON4S_SRL_CFG
from .flexiv_srl_actuator import FlexivSrlActuatorCfg

FLEXIV_CALIBRATED_ACTUATORS_CFG = {
    "arm": FlexivSrlActuatorCfg(
        joint_names_expr=["joint[1-7]"],
        stiffness=0.0,
        damping=0.0,
        armature={
            "joint1": 0.08170885995522859,
            "joint2": 0.07959564062121471,
            "joint3": 0.054731429262202536,
            "joint4": 0.06082938896954915,
            "joint5": 0.017225472160558586,
            "joint6": 0.009923436424807308,
            "joint7": 0.10140823223268003,
        },
        torque_bias={
            "joint1": 0.4587062714855268,
            "joint2": 0.3946923317490665,
            "joint3": 0.4515229561620764,
            "joint4": -2.3361567449329868,
            "joint5": 0.42683242600330207,
            "joint6": -0.17171096306623923,
            "joint7": 0.4369278549682054,
        },
        viscous_friction={
            "joint1": 0.9525406956777926,
            "joint2": 0.6938733078330017,
            "joint3": 0.2798654140662249,
            "joint4": 0.28600888292406257,
            "joint5": 0.7163979936171461,
            "joint6": 0.9328849270618766,
            "joint7": 1.4139282229788375,
        },
        coulomb_friction={
            "joint1": 0.5904188003426062,
            "joint2": 0.604429048902434,
            "joint3": 0.6225194229677167,
            "joint4": 0.2113129899697087,
            "joint5": 0.3814031210716772,
            "joint6": 0.30979144220923704,
            "joint7": 0.2800764844413306,
        },
        load_stiffness={
            "joint1": 6.372972482114328,
            "joint2": 5.822396262295285,
            "joint3": 5.261879212224905,
            "joint4": 5.427015791769129,
            "joint5": 5.434543371788081,
            "joint6": 6.972946383613007,
            "joint7": 11.063735232534185,
        },
        load_reference=FLEXIV_DEFAULT_STATE_CFG.joint_pos,
        coulomb_smoothing=0.02,
    ),
    "gripper": ImplicitActuatorCfg(joint_names_expr=["(?!joint[1-7]$).*"], stiffness=None, damping=None),
}

FLEXIV_RIZON4S_CALIBRATED_CFG = FLEXIV_RIZON4S_SRL_CFG.replace(actuators=FLEXIV_CALIBRATED_ACTUATORS_CFG)
