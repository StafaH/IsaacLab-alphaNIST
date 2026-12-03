# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST assembly: a Franka inserts, screws, or meshes the held part of one of 19 assemblies into its fixed part.

The MDP2 counterpart of ``IsaacContrib-Factory-Variant-Franka``. Each world keeps the assembly that the scene cloned
into it, so resets only write state, and the reset states come from a generator task per assembly.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg, Stage, Step
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import NewtonCfg

import isaaclab.sim as sim_utils
from isaaclab.envs.reset import ResetStateSamplerCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.nist.assembly_keypoints import PANDA_HAND
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES
from isaaclab_tasks.contrib.nist.config.franka_factory_cfg import FRANKA_ARM_SCALES
from isaaclab_tasks.contrib.nist.factory_env_cfg import FactoryPhysicsCfg
from isaaclab_tasks.contrib.nist.factory_variant_scene_cfg import FactoryVariantSceneCfg
from isaaclab_tasks.utils import PresetCfg

from . import mdp as nist
from . import resets

DECIMATION = 4
SIM_DT = 0.01  # 25 Hz control

robot = mdp2.Entity("robot")
fixed = mdp2.Entity("fixed_asset")
held = mdp2.Entity("held_asset")
board = mdp2.Entity("nistboard")
table = mdp2.Entity("table")
contact = mdp2.Entity("assembly_contact")
scene = mdp2.Entity("scene")
q = mdp2.quantities

hand = robot.bodies("panda_hand")
arm_joints = robot.joints(*FRANKA_ARM_SCALES)

assembly = {
    "fixed_pose_w": fixed.root_link_pose_w,
    "held_pose_w": held.root_link_pose_w,
    "variant": q.assembly,
    "table": mdp2.term_state("quantities.assembly", "table"),
}
"""The poses of the assembly's parts and its geometry."""

reset_state = {
    "joint_pos": robot.joint_pos,
    "joint_vel": robot.joint_vel,
    "fixed_pose_w": fixed.root_link_pose_w,
    "fixed_vel_w": fixed.root_com_vel_w,
    "held_pose_w": held.root_link_pose_w,
    "held_vel_w": held.root_com_vel_w,
    "board_pose_w": board.root_link_pose_w,
    "board_vel_w": board.root_com_vel_w,
}
"""A reset state: the robot's joints and the parts' and board's root states, as MDP1's reset states hold them."""


def _material(entity: mdp2.Entity, bodies: mdp2.SubsetSelector, friction: tuple[float, float]) -> mdp2.Event:
    return mdp2.Event(
        mdp.randomize_rigid_body_material,
        mode=mdp2.EventMode.STARTUP,
        inputs={"asset": entity, "body_ids": bodies},
        params={"friction_range": friction, "restitution_range": (0.0, 0.0)},
    )


TASK = mdp2.TaskCfg(
    actions={
        # Targets relative to the current joint positions, re-based before every physics step as in MDP1.
        "arm": mdp2.DirectAction(
            robot.joint_pos_target, scale=FRANKA_ARM_SCALES, offset=robot.joint_pos, subset=arm_joints
        ),
        # MDP1's binary joint position action: the fingers close where the action is negative.
        "gripper": mdp2.Action(
            mdp.binary_joint_position,
            inputs={"joint_ids": robot.joints("panda_finger.*")},
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"open_position": 0.04, "close_position": 0.0, "threshold": 0.0, "close_above": False},
        ),
    },
    quantities={
        "assembly": mdp2.Quantity(nist.assembly, inputs={"fixed_pose_w": fixed.root_link_pose_w}),
        "success": mdp2.Quantity(
            nist.success, inputs=assembly, params={"success_threshold": 0.001, "angle_threshold": 0.025}, record=True
        ),
        "abnormal": mdp2.Quantity(
            nist.joint_vel_out_of_limit,
            inputs={
                "joint_vel": robot.joint_vel,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": arm_joints,
            },
        ),
        "solver_fault": mdp2.Quantity(nist.solver_fault),
    },
    observations={
        "policy": {
            "held_asset_in_fixed_asset_frame": mdp2.Observation(
                nist.held_asset_in_fixed_asset_frame, inputs=assembly, history_length=5
            ),
            "end_effector_vel_lin_ang_b": mdp2.Observation(
                nist.body_velocity_b,
                inputs={
                    "body_com_vel_w": robot.body_com_vel_w,
                    "body_link_pose_w": robot.body_link_pose_w,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "body_ids": hand,
                },
                params={"offset": PANDA_HAND.gripper_center_grasp_point.pos},
                history_length=5,
            ),
            "joint_pos": mdp2.Observation(
                mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints(".*")}, history_length=5
            ),
            "prev_action": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}, history_length=5),
        },
        "perception": {
            "scene_point_cloud": mdp2.Observation(
                nist.scene_point_cloud_b,
                inputs={
                    "fixed_pose_w": fixed.root_link_pose_w,
                    "held_pose_w": held.root_link_pose_w,
                    "body_link_pose_w": robot.body_link_pose_w,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "variant": q.assembly,
                },
                params={"num_points": 768, "fixed_points": 256, "held_points": 256, "robot_points": 256},
                clip=(-2.0, 2.0),
            ),
        },
    },
    rewards={
        "action_l2": mdp2.Reward(nist.action_l2_clamped, inputs={"actions": mdp2.last_action}, weight=-1e-4),
        "action_rate_l2": mdp2.Reward(nist.action_rate_l2_clamped, inputs={"actions": mdp2.last_action}, weight=-1e-4),
        "joint_effort": mdp2.Reward(
            mdp.joint_torques_l2,
            inputs={"applied_effort": robot.applied_effort, "joint_ids": robot.joints("panda_joint[1-6]")},
            weight=-1e-4,
        ),
        "early_termination": mdp2.Reward(mdp.value, inputs={"value": q.abnormal}, weight=-0.01),
        "success_reward": mdp2.Reward(mdp.value, inputs={"value": q.success}, weight=100.0),
    },
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=14.0),
        # Past this force the held part can pass through the fixed one.
        "assembly_contact_force": mdp2.Termination(
            nist.pair_force_above, inputs={"force_matrix_w": contact.force_matrix_w}, params={"threshold": 50.0}
        ),
        "oob": mdp2.Termination(
            nist.out_of_bound,
            inputs={"pose_w": held.root_link_pose_w, "env_origins": scene.env_origins},
            params={"lower": (0.0, -0.675, -0.05), "upper": (1.0, 0.675, 1.0)},
        ),
        "abnormal": mdp2.Termination(mdp.is_positive, inputs={"value": q.abnormal}),
        "success": mdp2.Termination(mdp.is_positive, inputs={"value": q.success}),
        "solver_reset_required": mdp2.Termination(mdp.is_positive, inputs={"value": q.solver_fault}),
    },
    events={
        "robot_material": _material(robot, robot.bodies(".*"), (0.75, 0.75)),
        "finger_material": _material(robot, robot.bodies("panda_(left|right)finger"), (0.3, 0.5)),
        "board_material": _material(board, board.bodies(".*"), (0.35, 0.5)),
        "table_material": _material(table, table.bodies(".*"), (0.3, 0.6)),
        # MDP1 draws these once per world and applies them again after each reset swaps the meshes; the meshes here
        # stay, so they apply once.
        "variant_properties": mdp2.Event(
            nist.randomize_variant_properties,
            mode=mdp2.EventMode.STARTUP,
            inputs={"fixed": fixed, "held": held},
            params={
                "held_friction": (0.15, 1.0),
                "fixed_friction": (0.15, 1.0),
                "damping_ratio": (0.5, 1.0),
                "restitution": (0.0, 0.0),
                "mass_scale": (0.25, 4.0),
                "com_offset": (-0.002, 0.002),
                # The holes are part of the acrylic plate.
                "acrylic_variants": tuple(
                    i for i, name in enumerate(ASSEMBLY_VARIANT_NAMES) if name.startswith(("rod_insert", "peg_insert"))
                ),
                "acrylic_friction": (0.35, 0.5),
            },
        ),
        # Reset to the generated states of the world's assembly that the policy solves two times in three, with each
        # reset strategy drawn as often over the assemblies, as MDP1's reset accumulator.
        "reset": mdp2.Event(
            mdp.reset_to_states,
            inputs={
                "succeeded": q.success,
                "terminated": mdp2.terminated,
                "time_out": mdp2.time_out,
                "env_origins": scene.env_origins,
            },
            outputs=reset_state,
            params={
                "source": resets.FromStrategies(resets.RESET_STATE_GENERATOR, num_states_per_strategy=64),
                "groups": resets.variant_groups,
                "sampler": ResetStateSamplerCfg(
                    history_length=50,
                    scores=[resets.BalancedBetaScoreCfg(target=0.66, kappa=1.0, eps=1e-3)],
                    uniform_weight=0.0,
                ),
            },
        ),
    },
)
"""The MDP of the task."""


@configclass
class NistPhysicsCfg(PresetCfg):
    """Newton physics of the task: MDP1's MuJoCo Warp solver and SDF collision settings."""

    newton_mjwarp: NewtonCfg = FactoryPhysicsCfg().newton_mjwarp
    default: NewtonCfg = newton_mjwarp


@configclass
class NistEnvCfg(MDP2RLEnvCfg):
    """Configuration of the NIST assembly environment."""

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=NistPhysicsCfg()
    )
    scene: FactoryVariantSceneCfg = FactoryVariantSceneCfg()
    task: mdp2.TaskCfg = TASK
    decimation: int = DECIMATION

    def __post_init__(self):
        # The rewards of worlds whose solver faulted read state that is not finite: zero them after the rewards.
        self.step = list(self.step)
        self.step.insert(self.step.index(Step.EVALUATE) + 1, Stage(nist.zero_faulted_rewards))

    def play_mode(self):
        """Evaluate from uniformly drawn ``start_random`` states, as MDP1's play mode does, in 128 worlds."""
        super().play_mode()
        self.scene.num_envs = 128
        reset = self.task.events["reset"]
        params = {
            **reset.params,
            # MDP1 plays from a table of 500 states over the 19 assemblies.
            "source": resets.FromStrategies(
                resets.RESET_STATE_GENERATOR, num_states_per_strategy=26, strategies=("start_random",)
            ),
            "sampler": ResetStateSamplerCfg(history_length=50, scores=[], uniform_weight=1.0),
        }
        self.task = replace(self.task, events={**self.task.events, "reset": replace(reset, params=params)})
