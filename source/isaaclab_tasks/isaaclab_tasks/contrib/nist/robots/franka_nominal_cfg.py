# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Nominal Franka articulation, gains and replay parameters used by AlphaNIST."""

from pathlib import Path

from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from isaaclab_tasks.utils import preset

from .franka_libfranka_actuator import FrankaLibfrankaActuatorCfg

FRANKA_ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
FRANKA_ARM_STIFFNESS = (600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0)
FRANKA_ARM_DAMPING = (50.0, 50.0, 50.0, 50.0, 30.0, 25.0, 15.0)
FRANKA_ARM_ARMATURE = (0.6057, 0.6057, 0.4625, 0.4625, 0.2055, 0.2055, 0.2055)

# Newton contact material for Franka colliders needs explicit friction because a
# stiffness-only binding would zero mu. Friction 1.0 matches the robot USD's authored
# value; the robot_material startup event overrides it at initialization.
# (1e6, 2000) -> solref (1e-3, 1.0), damping-matched.
ROBOT_CONTACT_MATERIAL_CFG = preset(
    default=None,
    newton_mjwarp=[
        UsdPhysicsRigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        NewtonMaterialCfg(contact_stiffness=1.0e6, contact_damping=2000.0),
    ],
)


FRANKA_ACTUATORS_CFG = {
    # inspired by libfranka's joint_impedance_control.cpp
    "panda_arm": ImplicitActuatorCfg(
        joint_names_expr=["panda_joint[1-7]"],
        joint_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0},
        actuator_velocity_limit={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
        joint_velocity_limit={"panda_joint[1-4]": 20.0, "panda_joint[5-7]": 25.0},
        stiffness=dict(zip(FRANKA_ARM_JOINT_NAMES, FRANKA_ARM_STIFFNESS, strict=True)),
        damping=dict(zip(FRANKA_ARM_JOINT_NAMES, FRANKA_ARM_DAMPING, strict=True)),
        armature=dict(zip(FRANKA_ARM_JOINT_NAMES, FRANKA_ARM_ARMATURE, strict=True)),
    ),
    "panda_hand": ImplicitActuatorCfg(
        joint_names_expr=["panda_finger_joint1"],
        joint_effort_limit=70.0,
        actuator_velocity_limit=0.2,
        joint_velocity_limit=2.0,
        stiffness=350.0,
        damping=175.0,
        armature=0.1,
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

FRANKA_DEFAULT_STATE_CFG = ArticulationCfg.InitialStateCfg(
    joint_pos={
        "panda_joint1": 0.00871,
        "panda_joint2": -0.10368,
        "panda_joint3": -0.00794,
        "panda_joint4": -1.49139,
        "panda_joint5": -0.00083,
        "panda_joint6": 1.38774,
        "panda_joint7": 0.0,
        "panda_finger_joint2": 0.04,
    },
    pos=(0.0, 0.0, 0.0),
    rot=(0.0, 0.0, 0.0, 1.0),
)

FRANKA_PANDA_PHYSX_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/franka_panda.usda",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    ),
    init_state=FRANKA_DEFAULT_STATE_CFG,
    actuators=FRANKA_ACTUATORS_CFG,
)


FRANKA_PANDA_NEWTON_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(Path(__file__).parents[1] / "assets/FrankaEmika/franka_panda_alphanist.usda"),
        activate_contact_sensors=True,
        # Newton/MuJoCo: leave gravity ON and compensate it per-body via mjc:gravcomp,
        # instead of PhysX's disable_gravity hack. gravcomp=1.0 = full compensation.
        rigid_props=sim_utils.MujocoRigidBodyPropertiesCfg(gravcomp=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.005,
            rest_offset=0.0,
            mesh_collision_property=sim_utils.NewtonMeshCollisionPropertiesCfg(mesh_approximation_name="convexHull"),
        ),
        physics_material=ROBOT_CONTACT_MATERIAL_CFG,
        joint_drive_props=sim_utils.JointDrivePropertiesCfg(ensure_drives_exist=True),
    ),
    init_state=FRANKA_DEFAULT_STATE_CFG,
    actuators=FRANKA_ACTUATORS_CFG,
)


# Explicit libfranka control uses the same nominal gains and inertia as training.
# Keep its execution type unset until the model-backed training actuator is wired.
FRANKA_LIBFRANKA_ACTUATORS_CFG = {
    **FRANKA_ACTUATORS_CFG,
    "panda_arm": FrankaLibfrankaActuatorCfg(
        joint_names_expr=["panda_joint[1-7]"],
        actuator_effort_limit=FRANKA_ACTUATORS_CFG["panda_arm"].joint_effort_limit,
        actuator_velocity_limit=FRANKA_ACTUATORS_CFG["panda_arm"].actuator_velocity_limit,
        joint_velocity_limit=FRANKA_ACTUATORS_CFG["panda_arm"].joint_velocity_limit,
        stiffness=FRANKA_ACTUATORS_CFG["panda_arm"].stiffness,
        damping=FRANKA_ACTUATORS_CFG["panda_arm"].damping,
        armature=FRANKA_ACTUATORS_CFG["panda_arm"].armature,
        viscous_friction=0.0,
    ),
    "panda_hand": FrankaLibfrankaActuatorCfg(
        joint_names_expr=["panda_finger_joint1"],
        actuator_effort_limit=FRANKA_ACTUATORS_CFG["panda_hand"].joint_effort_limit,
        actuator_velocity_limit=FRANKA_ACTUATORS_CFG["panda_hand"].actuator_velocity_limit,
        joint_velocity_limit=FRANKA_ACTUATORS_CFG["panda_hand"].joint_velocity_limit,
        stiffness=FRANKA_ACTUATORS_CFG["panda_hand"].stiffness,
        damping=FRANKA_ACTUATORS_CFG["panda_hand"].damping,
        armature=FRANKA_ACTUATORS_CFG["panda_hand"].armature,
    ),
}

FRANKA_PANDA_LIBFRANKA_CFG = FRANKA_PANDA_NEWTON_CFG.replace(
    spawn=FRANKA_PANDA_NEWTON_CFG.spawn.replace(
        usd_path=str(Path(__file__).parents[1] / "assets/FrankaEmika/franka_panda_alphanist_fmb_d405.usda"),
        rigid_props=sim_utils.MujocoRigidBodyPropertiesCfg(gravcomp=0.0),
    ),
    actuators=FRANKA_LIBFRANKA_ACTUATORS_CFG,
)
