# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest
import torch
from gymnasium.envs.registration import registry

import isaaclab.envs.mdp as mdp
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.managers import SceneEntityCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

_TASK = "Isaac-Reach-Franka"
_CONTRIB_DIFFIK_TASK = "IsaacContrib-Reach-Franka-IK-Rel"
_CONTRIB_DIFFIK_ABS_TASK = "IsaacContrib-Reach-Franka-IK-Abs"
_NEWTON_IK_TASK = "Isaac-Reach-Franka-Newton-IK-Rel"
_NEWTON_IK_V0_TASK = "Isaac-Reach-Franka-Newton-IK-Rel-v0"
_OSC_TASK = "Isaac-Reach-Franka-OSC"


def _load_env_cfg(*presets: str):
    return _load_reach_env_cfg(_TASK, *presets)


def _load_reach_env_cfg(task: str, *presets: str):
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    return resolve_presets(cfg, selected=presets)


def _without_actions(cfg):
    cfg_dict = cfg.to_dict()
    cfg_dict.pop("actions")
    return cfg_dict


def test_reach_uses_controller_neutral_franka_config_module():
    entry_point = registry[_TASK].kwargs["env_cfg_entry_point"]

    assert entry_point.endswith(".franka_reach_env_cfg:FrankaReachEnvCfg")
    assert _CONTRIB_DIFFIK_TASK not in registry
    assert _NEWTON_IK_TASK not in registry
    assert _NEWTON_IK_V0_TASK not in registry


def test_reach_diffik_abs_legacy_task_is_a_deprecated_alias():
    spec = registry[_CONTRIB_DIFFIK_ABS_TASK]

    assert spec.kwargs["deprecated"] == {"alias": "--task Isaac-Reach-Franka physics=isaacsim_physx presets=diffik_abs"}
    with pytest.warns(FutureWarning, match="presets=diffik_abs"):
        legacy_cfg = load_cfg_from_registry(_CONTRIB_DIFFIK_ABS_TASK, "env_cfg_entry_point")

    canonical_cfg = _load_env_cfg("diffik_abs", "isaacsim_physx")
    legacy_cfg = resolve_presets(legacy_cfg)
    assert legacy_cfg.to_dict() == canonical_cfg.to_dict()


_REACH_PRESET_CASES = [
    (_TASK, (), "JointPositionActionCfg", "NewtonCfg"),
    (_TASK, ("isaacsim_physx",), "JointPositionActionCfg", "PhysxCfg"),
    (_TASK, ("newton_mjwarp",), "JointPositionActionCfg", "NewtonCfg"),
    (_TASK, ("ovphysx",), "JointPositionActionCfg", "OvPhysxCfg"),
    (_TASK, ("diffik",), "DifferentialInverseKinematicsActionCfg", "NewtonCfg"),
    (_TASK, ("diffik", "isaacsim_physx"), "DifferentialInverseKinematicsActionCfg", "PhysxCfg"),
    (_TASK, ("diffik", "newton_mjwarp"), "DifferentialInverseKinematicsActionCfg", "NewtonCfg"),
    (_TASK, ("diffik_abs", "isaacsim_physx"), "DifferentialInverseKinematicsActionCfg", "PhysxCfg"),
    (_TASK, ("diffik_abs", "newton_mjwarp"), "DifferentialInverseKinematicsActionCfg", "NewtonCfg"),
    (_TASK, ("diffik_abs", "ovphysx"), "DifferentialInverseKinematicsActionCfg", "OvPhysxCfg"),
    (_TASK, ("newton_ik", "newton_mjwarp"), "NewtonInverseKinematicsActionCfg", "NewtonCfg"),
    ("Isaac-Reach-UR10", (), "JointPositionActionCfg", "NewtonCfg"),
    ("Isaac-Reach-UR10", ("isaacsim_physx",), "JointPositionActionCfg", "PhysxCfg"),
    ("Isaac-Reach-UR10", ("newton_mjwarp",), "JointPositionActionCfg", "NewtonCfg"),
]


@pytest.mark.parametrize(
    ("task", "presets", "action_type", "physics_type"),
    [pytest.param(*case, id=f"{case[0]}-{'-'.join(case[1]) or 'default'}") for case in _REACH_PRESET_CASES],
)
def test_reach_presets_resolve_supported_combinations(task, presets, action_type, physics_type):
    cfg = _load_reach_env_cfg(task, *presets)

    cfg.validate()
    assert type(cfg.actions.arm_action).__name__ == action_type
    assert type(cfg.sim.physics).__name__ == physics_type
    assert type(cfg.scene.table).__name__ == "AssetBaseCfg"
    assert cfg.sim.dt == pytest.approx(1.0 / 120.0)
    assert cfg.decimation == 4
    assert cfg.sim.dt * cfg.decimation == pytest.approx(1.0 / 30.0)


def test_reach_ur10_physics_presets_change_only_physics():
    """UR10 backend selections must preserve the task configuration."""
    physx = _load_reach_env_cfg("Isaac-Reach-UR10", "isaacsim_physx")
    newton = _load_reach_env_cfg("Isaac-Reach-UR10", "newton_mjwarp")

    physx_cfg = physx.to_dict()
    newton_cfg = newton.to_dict()
    physx_cfg["sim"].pop("physics")
    newton_cfg["sim"].pop("physics")
    assert physx_cfg == newton_cfg


def test_reach_ur10_uses_shared_mdp_and_arm_motion_penalty():
    """UR10 retains its shared action, reward, and success contracts."""
    cfg = _load_reach_env_cfg("Isaac-Reach-UR10", "isaacsim_physx")

    assert cfg.actions.arm_action.joint_names == [".*"]
    assert cfg.actions.arm_action.scale == pytest.approx(0.5)
    assert cfg.actions.arm_action.clip is None
    assert cfg.rewards.joint_vel.params["asset_cfg"].joint_names == [".*"]
    assert cfg.rewards.action_rate.weight == pytest.approx(-0.0001)
    assert cfg.rewards.action_magnitude.weight == pytest.approx(-0.005)
    assert cfg.rewards.joint_vel.weight == pytest.approx(-0.0001)
    assert cfg.terminations.success.params == {"command_name": "ee_pose"}
    assert cfg.commands.ee_pose.position_success_threshold == pytest.approx(0.05)
    assert cfg.commands.ee_pose.orientation_success_threshold == pytest.approx(0.2)


def test_reach_action_presets_change_only_the_action_configuration():
    joint_pos_physx = _load_env_cfg("joint_pos", "isaacsim_physx")
    diffik_physx = _load_env_cfg("diffik", "isaacsim_physx")
    joint_pos_newton = _load_env_cfg("joint_pos", "newton_mjwarp")
    diffik_newton = _load_env_cfg("diffik", "newton_mjwarp")
    newton_ik = _load_env_cfg("newton_ik", "newton_mjwarp")

    assert _load_env_cfg().actions.arm_action.to_dict() == joint_pos_newton.actions.arm_action.to_dict()
    assert _without_actions(joint_pos_physx) == _without_actions(diffik_physx)
    assert _without_actions(joint_pos_newton) == _without_actions(diffik_newton)
    assert _without_actions(joint_pos_newton) == _without_actions(newton_ik)


def test_reach_penalizes_action_magnitude_rate_and_physical_joint_motion():
    rewards = _load_env_cfg().rewards
    action_rate = rewards.action_rate
    action_magnitude = rewards.action_magnitude
    joint_vel = rewards.joint_vel

    assert action_rate.func.__name__ == "action_rate_l2"
    assert action_rate.weight == pytest.approx(-0.0001)
    assert action_magnitude.func.__name__ == "action_l2"
    assert action_magnitude.weight == pytest.approx(-0.005)
    assert joint_vel.func.__name__ == "joint_vel_l2"
    assert joint_vel.weight == pytest.approx(-0.0001)
    assert joint_vel.params["asset_cfg"].joint_names == ["panda_joint.*"]
    assert _load_env_cfg().curriculum.joint_vel.params == {
        "term_name": "joint_vel",
        "weight": -0.001,
        "num_steps": 4500,
    }
    assert _load_env_cfg().curriculum.action_rate.params == {
        "term_name": "action_rate",
        "weight": -0.005,
        "num_steps": 4500,
    }
    assert "end_effector_position_tracking_fine_grained" not in rewards.to_dict()


def test_reach_diffik_abs_does_not_penalize_absolute_pose_magnitude():
    absolute_rewards = _load_env_cfg("diffik_abs", "newton_mjwarp").rewards
    relative_rewards = _load_env_cfg("diffik", "newton_mjwarp").rewards

    assert absolute_rewards.action_magnitude.weight == 0.0
    assert relative_rewards.action_magnitude.weight == pytest.approx(-0.005)
    assert absolute_rewards.action_rate.weight == relative_rewards.action_rate.weight == pytest.approx(-0.0001)


def test_reach_success_requires_position_and_orientation():
    cfg = _load_env_cfg()
    success = cfg.terminations.success

    assert cfg.commands.ee_pose.position_success_threshold == pytest.approx(0.05)
    assert cfg.commands.ee_pose.orientation_success_threshold == pytest.approx(0.2)
    assert success.func is mdp.pose_command_success
    assert success.params == {"command_name": "ee_pose"}
    assert cfg.rewards.success.func.__name__ == "is_terminated_term"
    assert cfg.rewards.success.weight == pytest.approx(10.0)
    assert cfg.rewards.success.params == {"term_keys": ["success"]}

    angles = torch.tensor([0.19, 0.19, 0.21])
    body_quaternions = torch.zeros(3, 1, 4)
    body_quaternions[:, 0, 2] = torch.sin(angles / 2)
    body_quaternions[:, 0, 3] = torch.cos(angles / 2)
    command_values = torch.zeros(3, 7)
    command_values[:, 6] = 1.0
    robot_data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.zeros(3, 3)),
        root_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)),
        body_pos_w=SimpleNamespace(torch=torch.tensor([[[0.04, 0.0, 0.0]], [[0.06, 0.0, 0.0]], [[0.04, 0.0, 0.0]]])),
        body_quat_w=SimpleNamespace(torch=body_quaternions),
    )
    command = object.__new__(mdp.UniformPoseCommand)
    command.robot = SimpleNamespace(data=robot_data)
    command.body_idx = 0
    command.pose_command_b = command_values
    command.pose_command_w = torch.zeros_like(command_values)
    command.cfg = cfg.commands.ee_pose
    command._env = SimpleNamespace(num_envs=3, device=torch.device("cpu"))
    command._track_success = True
    command._succeeded = torch.zeros(3, dtype=torch.bool)

    class CommandManager:
        def get_term(self, name):
            assert name == "ee_pose"
            return command

    env = SimpleNamespace(command_manager=CommandManager())
    succeeded = mdp.pose_command_success(env, **success.params)

    assert torch.equal(succeeded, torch.tensor([True, False, False]))
    assert torch.equal(command._succeeded, succeeded)

    command.cfg = command.cfg.replace(orientation_success_threshold=None)
    command._succeeded.zero_()
    position_only_succeeded = mdp.pose_command_success(env, **success.params)

    assert torch.equal(position_only_succeeded, torch.tensor([True, False, True]))


def test_reach_osc_uses_explicit_effort_limited_actuator():
    cfg = load_cfg_from_registry(_OSC_TASK, "env_cfg_entry_point")
    arm_actuator = cfg.scene.robot.actuators["panda_arm"]

    assert cfg.scene.robot.spawn.usd_path.endswith("/Robots/FrankaEmika/franka_panda.usda")
    assert isinstance(arm_actuator, IdealPDActuatorCfg)
    assert arm_actuator.effort_limit is None
    assert arm_actuator.stiffness == 0.0
    assert arm_actuator.damping == 0.0


def test_reach_newton_uses_high_frequency_solver_timing():
    cfg = _load_env_cfg("newton_mjwarp")

    assert cfg.sim.physics.use_cuda_graph is True
    assert cfg.sim.physics.num_substeps == 2
    assert cfg.sim.physics.solver_cfg.update_data_interval == 2
    assert cfg.sim.dt / cfg.sim.physics.num_substeps == pytest.approx(1.0 / 240.0)
    assert cfg.decimation * cfg.sim.physics.num_substeps == 8


def test_reach_joint_position_action_configuration():
    action = _load_env_cfg().actions.arm_action

    assert action.asset_name == "robot"
    assert action.joint_names == ["panda_joint.*"]
    assert action.scale == 0.5
    assert action.use_default_offset is True
    assert action.clip is None


def test_reach_diffik_action_configuration():
    action = _load_env_cfg("diffik").actions.arm_action

    assert action.asset_name == "robot"
    assert action.joint_names == ["panda_joint.*"]
    assert action.body_name == "panda_hand"
    assert action.controller.command_type == "pose"
    assert action.controller.use_relative_mode is True
    assert action.controller.ik_method == "dls"
    assert action.controller.ik_params == {"lambda_val": 0.01}
    assert action.scale == (0.05, 0.05, 0.05, 0.5, 0.5, 0.5)
    assert action.body_offset.pos == [0.0, 0.0, 0.107]
    assert action.clip is None


def test_reach_diffik_action_configuration_is_identical_across_backends():
    physx_action = _load_env_cfg("diffik", "isaacsim_physx").actions.arm_action
    newton_action = _load_env_cfg("diffik", "newton_mjwarp").actions.arm_action

    assert physx_action.to_dict() == newton_action.to_dict()
    assert newton_action.controller.ik_params == {"lambda_val": 0.01}
    assert newton_action.scale == (0.05, 0.05, 0.05, 0.5, 0.5, 0.5)
    assert newton_action.clip is None


def test_reach_diffik_abs_action_configuration():
    cfg = _load_env_cfg("diffik_abs", "isaacsim_physx")
    action = cfg.actions.arm_action
    controller = DifferentialIKController(action.controller, num_envs=1, device="cpu")

    assert action.controller.use_relative_mode is False
    assert action.controller.ik_params == {"lambda_val": 0.45}
    assert controller.action_dim == 7
    assert action.body_offset is None
    assert action.scale == 1.0
    assert _load_env_cfg("joint_pos", "isaacsim_physx").scene.robot.spawn.rigid_props.disable_gravity is False
    assert cfg.scene.robot.spawn.rigid_props.disable_gravity is True


def test_reach_newton_ik_action_configuration():
    cfg = _load_env_cfg("newton_ik", "newton_mjwarp")
    action = cfg.actions.arm_action
    diffik_action = _load_env_cfg("diffik", "newton_mjwarp").actions.arm_action

    assert action.asset_name == "robot"
    assert action.joint_names == ["panda_joint.*"]
    assert action.controller.optimizer == "lm"
    assert action.controller.jacobian_mode == "analytic"
    assert action.controller.iterations == 4
    assert len(action.objectives) == 2
    assert action.objectives[0].body_name == "panda_hand"
    assert action.objectives[0].body_offset_pos == (0.0, 0.0, 0.107)
    assert action.objectives[0].command_type == "pose"
    assert action.objectives[0].use_relative_mode is True
    assert action.objectives[0].scale == (0.05, 0.05, 0.05, 0.25, 0.25, 0.25)
    assert diffik_action.scale == (0.05, 0.05, 0.05, 0.5, 0.5, 0.5)
    assert action.objectives[0].rotation_weight == 2.0
    assert action.objectives[1].weight == 0.1
    assert action.clip is None


def test_reach_newton_ik_rejects_physx():
    cfg = _load_env_cfg("newton_ik", "isaacsim_physx")

    with pytest.raises(ValueError, match="requires a Newton physics preset"):
        cfg.validate()


@pytest.mark.parametrize("backend", ["newton_mjwarp", "isaacsim_physx"])
def test_precise_reach_uses_joint_control_and_tool_frame(backend):
    cfg = _load_reach_env_cfg("Isaac-Reach-Franka-Precise", backend)
    cfg.validate()

    assert cfg.sim.physics.to_dict() == _load_env_cfg(backend).sim.physics.to_dict()
    assert isinstance(cfg.actions.arm_action, mdp.JointPositionActionCfg)
    assert cfg.commands.ee_pose.tcp_offset == (0.0, 0.0, 0.107)
    assert cfg.commands.ee_pose.position_success_threshold == pytest.approx(0.0025)
    assert cfg.commands.ee_pose.orientation_success_threshold == pytest.approx(torch.pi / 180.0)
    assert min(cfg.commands.ee_pose.resampling_time_range) > cfg.episode_length_s + cfg.sim.dt * cfg.decimation
    assert cfg.rewards.action_magnitude.weight == 0.0
    assert cfg.rewards.fine_position.params["orientation_gate_std"] is None
    assert cfg.curriculum.action_rate is None
    assert cfg.observations.policy.tcp_error is not None
    assert cfg.observations.policy.tcp_velocity is not None
    assert cfg.events.reset_gripper_joints.params["position_range"] == (0.0, 0.0)
    arm = cfg.scene.robot.actuators["panda_arm"]
    names = [f"panda_joint{index}" for index in range(1, 8)]
    assert [arm.stiffness[name] for name in names] == [600, 600, 600, 600, 250, 150, 50]
    assert [arm.damping[name] for name in names] == [50, 50, 50, 50, 30, 25, 15]


def test_precise_reach_rejects_unvalidated_ovphysx():
    cfg = _load_reach_env_cfg("Isaac-Reach-Franka-Precise", "newton_mjwarp")
    cfg.sim.physics = _load_env_cfg("ovphysx").sim.physics
    with pytest.raises(ValueError, match="requires Isaac Sim PhysX or Newton MJWarp"):
        cfg.validate()


def _precise_command(num_envs=2):
    from isaaclab_tasks.core.reach.precise_mdp import PrecisePoseCommand, PrecisePoseCommandCfg

    cfg = PrecisePoseCommandCfg(
        asset_name="robot",
        body_name="panda_hand",
        debug_vis=False,
        resampling_time_range=(12.0, 12.0),
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.35, 0.65), pos_y=(-0.2, 0.2), pos_z=(0.15, 0.5), roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0)
        ),
    )
    pose = torch.zeros(num_envs, 1, 7)
    pose[:, :, 6] = 1.0
    velocity = torch.zeros(num_envs, 1, 6)
    root_quaternion = torch.zeros(num_envs, 4)
    root_quaternion[:, 3] = 1.0
    robot = SimpleNamespace(
        find_bodies=lambda name: ([0], [name]),
        data=SimpleNamespace(
            body_link_pose_w=SimpleNamespace(torch=pose),
            body_link_vel_w=SimpleNamespace(torch=velocity),
            root_pos_w=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
            root_quat_w=SimpleNamespace(torch=root_quaternion),
        ),
    )
    env = SimpleNamespace(
        scene={"robot": robot},
        num_envs=num_envs,
        device="cpu",
        step_dt=1.0 / 30.0,
        common_step_counter=0,
        extras={},
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda command: None)),
    )
    command = PrecisePoseCommand(cfg, env)
    command.pose_command_b[:, 2] = cfg.tcp_offset[2]
    command.pose_command_b[:, 3:] = root_quaternion
    return command, env


def test_precise_success_requires_an_uninterrupted_slow_hold():
    command, env = _precise_command()
    for step in range(1, 6):
        env.common_step_counter = step
        assert not command.compute_success().any()
        command._update_metrics()
        assert not command.compute_success().any()
        assert not command._succeeded.any()

    env.common_step_counter = 6
    command.robot.data.body_link_vel_w.torch[1, 0, 0] = 0.03
    assert torch.equal(command.compute_success(), torch.tensor([True, False]))
    assert command.metrics["hold_time"][0] == pytest.approx(0.2)
    command.robot.data.body_link_vel_w.torch.zero_()
    for step in range(7, 12):
        env.common_step_counter = step
        assert not command.compute_success()[1]
    env.common_step_counter = 12
    assert command.compute_success().all()
    command.reset(torch.tensor([0]))
    assert env.extras["successes"].all()


@pytest.mark.parametrize("failure", ["position", "orientation", "angular_speed"])
def test_precise_success_rejects_each_pose_and_speed_violation(failure):
    command, env = _precise_command(1)
    if failure == "position":
        command.pose_command_b[:, 0] = 0.005
    elif failure == "orientation":
        command.pose_command_b[:, 3] = torch.sin(torch.tensor(0.05))
        command.pose_command_b[:, 6] = torch.cos(torch.tensor(0.05))
    else:
        command.robot.data.body_link_vel_w.torch[:, :, 5] = 0.11
    for step in range(1, 8):
        env.common_step_counter = step
        assert not command.compute_success().any()
    assert not command._succeeded.any()


def test_precise_tcp_geometry_includes_rotated_offset_and_angular_velocity():
    command, _ = _precise_command(1)
    half_angle = torch.tensor(torch.pi / 4.0)
    command.robot.data.body_link_pose_w.torch[0, 0, 3:] = torch.tensor(
        [0.0, torch.sin(half_angle), 0.0, torch.cos(half_angle)]
    )
    command.robot.data.body_link_vel_w.torch[0, 0, 5] = 2.0
    position, _, linear_velocity, _ = command.tcp_state_w()
    assert torch.allclose(position[0], torch.tensor([0.107, 0.0, 0.0]), atol=1.0e-7)
    assert torch.allclose(linear_velocity[0], torch.tensor([0.0, 0.214, 0.0]), atol=1.0e-7)


def test_precise_resampling_clears_only_selected_hold_counters():
    command, env = _precise_command()
    for step in range(1, 6):
        env.common_step_counter = step
        command.compute_success()
    command.reset(torch.tensor([0]))
    command.pose_command_b[0] = command.pose_command_b[1]
    env.common_step_counter = 6
    assert torch.equal(command.compute_success(), torch.tensor([False, True]))


def test_precise_success_can_continue_without_repeating_the_bonus():
    from isaaclab_tasks.core.reach.precise_mdp import precise_first_success, precise_success

    command, env = _precise_command(1)
    env.command_manager = SimpleNamespace(get_term=lambda name: command)
    env.termination_manager = SimpleNamespace(time_outs=torch.zeros(1, dtype=torch.bool))
    for step in range(1, 8):
        env.common_step_counter = step
        assert not precise_success(env, "ee_pose", terminate=False).any()
        assert precise_first_success(env, "ee_pose").item() == float(step == 6)
    assert env.extras["successes"].all()
    command.pose_command_b[:, 0] = 0.1
    env.common_step_counter = 8
    precise_success(env, "ee_pose", terminate=False)
    assert env.extras["successes"].all()
    command.pose_command_b[:, 0] = 0.0
    for step in range(9, 15):
        env.common_step_counter = step
        precise_success(env, "ee_pose", terminate=False)
        assert precise_first_success(env, "ee_pose").item() == 0.0


def test_precise_rewards_and_observations_measure_the_same_tool_error():
    from isaaclab_tasks.core.reach.precise_mdp import precise_pose_tracking, precise_settling, precise_tcp_error

    command, env = _precise_command()
    env.command_manager = SimpleNamespace(get_term=lambda name: command)
    command.pose_command_b[:, 0] = torch.tensor([0.002, 0.02])
    errors = precise_tcp_error(env, "ee_pose")
    assert torch.allclose(errors[:, 0], torch.tensor([0.002, 0.02]))
    tracking = precise_pose_tracking(env, "ee_pose", std=0.01)
    assert 0.0 < tracking[1] < tracking[0] < 1.0
    settled = precise_settling(env, "ee_pose")
    command.robot.data.body_link_vel_w.torch[:, :, 0] = 0.1
    assert torch.all(precise_settling(env, "ee_pose") < settled)


@pytest.mark.parametrize("angle", [0.0, 0.1, 0.3])
def test_precise_position_reward_can_wait_for_orientation_alignment(angle):
    import math

    from isaaclab_tasks.core.reach.precise_mdp import precise_pose_tracking

    command, env = _precise_command()
    env.command_manager = SimpleNamespace(get_term=lambda name: command)
    command.pose_command_b[:, 0] = 0.002
    command.pose_command_b[:, 5] = math.sin(angle / 2.0)
    command.pose_command_b[:, 6] = math.cos(angle / 2.0)

    ungated = precise_pose_tracking(env, "ee_pose", std=0.01)
    assert torch.allclose(ungated, torch.full_like(ungated, 1.0 - math.tanh(0.2)))
    gated = precise_pose_tracking(env, "ee_pose", std=0.01, orientation_gate_std=0.1)
    assert torch.allclose(gated, ungated * math.exp(-((angle / 0.1) ** 2)), atol=1.0e-6)


@pytest.mark.parametrize("std", [0.0, -0.1])
def test_precise_position_reward_rejects_invalid_orientation_gate(std):
    from isaaclab_tasks.core.reach.precise_mdp import precise_pose_tracking

    command, env = _precise_command()
    env.command_manager = SimpleNamespace(get_term=lambda name: command)
    with pytest.raises(ValueError, match="orientation_gate_std must be positive"):
        precise_pose_tracking(env, "ee_pose", std=0.01, orientation_gate_std=std)


def test_precise_reset_samples_uniform_offsets_without_clipping_pileup():
    from isaaclab_tasks.core.reach.precise_mdp import precise_reset_joints

    count = 512
    default = torch.tensor([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741]).repeat(count, 1)
    limits = torch.stack((default - 0.1, default + 0.2), dim=-1)
    positions = []
    velocities = []
    robot = SimpleNamespace(
        data=SimpleNamespace(
            default_joint_pos=SimpleNamespace(torch=default), soft_joint_pos_limits=SimpleNamespace(torch=limits)
        ),
        write_joint_position_to_sim_index=lambda **kwargs: positions.append(kwargs["position"]),
        write_joint_velocity_to_sim_index=lambda **kwargs: velocities.append(kwargs["velocity"]),
    )
    precise_reset_joints(
        SimpleNamespace(scene={"robot": robot}),
        torch.arange(count),
        (-0.15, 0.15),
        SceneEntityCfg("robot"),
    )
    offsets = positions[0] - default
    assert torch.all(offsets >= -0.1 - 1.0e-6)
    assert torch.all(offsets <= 0.15 + 1.0e-6)
    assert torch.all(offsets.std(dim=0) > 0.05)
    assert torch.count_nonzero(torch.isclose(positions[0], limits[..., 0], atol=1.0e-7, rtol=0.0)) < 2
    assert torch.count_nonzero(velocities[0]) == 0
