# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset states of the NIST task: the generator task, its source, and the sampling score.

The states come from :data:`RESET_STATE_GENERATOR`, which MDP2's ``reset_to_states`` rolls at startup, as MDP1's reset
accumulator does. Its ``propose`` event places the board, the parts, and the robot with one of seven
:data:`STRATEGIES` per world, and its terminations reject the proposals that collide, leave the workspace, or that
the inverse kinematics did not reach. :class:`FromStrategies` keeps as many states of each strategy for every
assembly, and :class:`BalancedBetaScore` samples them as MDP1 does: by success rate within each strategy and
assembly, with the strategies drawn equally often over the assemblies.

Generation runs once, on the host, so the event and the collision checks are Python hooks that reuse MDP1's inverse
kinematics, assembly profiles, and signed-distance collision checks.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term, TermContext, mdp
from isaaclab_experimental.mdp2.mdp import reset_states
from isaaclab_experimental.mdp2.mdp.reset_states import StateGenerator

import isaaclab.utils.math as math_utils
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.envs.reset import SamplingScoreCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.nist.assembly_keypoints import PANDA_HAND
from isaaclab_tasks.contrib.nist.assembly_profile import UniformPoseNoise
from isaaclab_tasks.contrib.nist.assembly_profile_cfg import UniformPoseNoiseCfg
from isaaclab_tasks.contrib.nist.mdp.observations import _sample_variant_points
from isaaclab_tasks.contrib.nist.utils.collision_analyzer import CollisionAnalyzer
from isaaclab_tasks.contrib.nist.utils.collision_analyzer_cfg import CollisionAnalyzerCfg

from . import mdp as nist
from .geometry import variant_geometry

GRASP_OFFSET = PANDA_HAND.gripper_center_grasp_point
"""Grasp frame of the gripper in the hand frame."""

MIN_SETTLED_POSES = 32
"""Resting poses of the held part per variant that ``start_pick`` draws from. MDP1 keeps one per world of a variant,
too few for a reliable draw at a few worlds per variant."""


def variant_groups(ctx: TermContext) -> torch.Tensor:
    """Group the worlds by assembly variant: the scene clones the board, fixed, and held variant ``i`` together."""
    return torch.unique(reset_states.prototype_groups(ctx), return_inverse=True)[1]


# The proposal event.


def _apply(name: str, geometry, variants: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """Compose a variant keypoint onto root poses ``(N, 7)``."""
    offset = geometry.offset(name, variants)
    pos, quat = math_utils.combine_frame_transforms(pose[:, :3], pose[:, 3:], offset[:, :3], offset[:, 3:])
    return torch.cat((pos, quat), -1)


def _remove(name: str, geometry, variants: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """Solve the root poses ``(N, 7)`` that put a variant keypoint at ``pose``."""
    offset = geometry.offset(name, variants)
    inverse_q = math_utils.quat_inv(offset[:, 3:])
    inverse_p = -math_utils.quat_apply(inverse_q, offset[:, :3])
    pos, quat = math_utils.combine_frame_transforms(pose[:, :3], pose[:, 3:], inverse_p, inverse_q)
    return torch.cat((pos, quat), -1)


def _remove_sampled_keypoint(name: str, geometry, variants: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """Solve root poses that put one equivalent keypoint, drawn per row, at ``pose``."""
    poses, counts = geometry.keypoints[name]
    choices = (torch.rand(len(variants), device=pose.device) * counts[variants]).long()
    selected = poses[variants, choices]
    inverse_q = math_utils.quat_inv(selected[:, 3:])
    pos, quat = math_utils.combine_frame_transforms(
        pose[:, :3], pose[:, 3:], -math_utils.quat_apply(inverse_q, selected[:, :3]), inverse_q
    )
    return torch.cat((pos, quat), -1)


def _uniform_pose(ranges: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample positions and rotations from ``(6, 2)`` or ``(N, 6, 2)`` ranges of x, y, z, roll, pitch, yaw."""
    samples = math_utils.sample_uniform(ranges[..., 0], ranges[..., 1], (count, 6), device=ranges.device)
    return samples[:, :3], math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])


def _ranges(pose_range: dict[str, tuple[float, float]], device: str) -> torch.Tensor:
    axes = ("x", "y", "z", "roll", "pitch", "yaw")
    return torch.tensor([pose_range.get(axis, (0.0, 0.0)) for axis in axes], device=device)


@dataclass(frozen=True)
class _Gripper:
    """Where MDP1's ``reset_variant_end_effector_around_asset`` solves the gripper: about a keypoint of a part."""

    part: str  # "held" or "fixed"
    keypoint: str  # "held_grasp_middle" or "fixed_tip"
    pose_range: dict[str, tuple[float, float]] | str  # About the keypoint, or the name of a variant's range
    iterations: tuple[int, int]  # Range of the solve's iteration count, drawn once per strategy
    upright: bool = False  # About the keypoint's yaw alone, in the robot's root frame
    tolerance: tuple[float, float] | None = None  # Largest position [m] and rotation [rad] error of a kept state


@dataclass(frozen=True)
class Strategy:
    """One of MDP1's reset strategies: it places the held part, solves the gripper, then closes the jaws on the part."""

    held: str  # "drop", "assembled", "near_assembled", "settled", or "in_hand" (placed after the gripper)
    gripper: _Gripper
    loose_grip: bool  # Whether the jaws may open anywhere up to wide open, rather than just around the part


_GRASP = {"x": (-0.005, 0.005), "y": (-0.005, 0.005), "z": (-0.015, 0.025), "roll": (-0.1, 0.1)}
_HELD_DROP_RANGE = {"x": (0.0, 0.5), "y": (-0.5, 0.5), "roll": (-1.57, 1.57), "pitch": (-1.57, 1.57)}
_NEAR_ASSEMBLED_NOISE = UniformPoseNoise(
    UniformPoseNoiseCfg(
        x=(-0.002, 0.002), y=(-0.002, 0.002), z=(0.0, 0.01), roll=(-0.3, 0.3), pitch=(-0.3, 0.3), yaw=(-0.5, 0.5)
    )
)
_IN_HAND_RANGE = {"x": (-0.005, 0.005), "y": (-0.005, 0.005), "z": (-0.005, 0.005), "pitch": (-2.0, 2.0)}
_ABOUT_HELD = {**_GRASP, "yaw": (-2.09, 2.09)}
_SOLVED = (0.001, 0.05)

STRATEGIES = {
    "start_random": Strategy(
        held="drop",
        gripper=_Gripper("held", "held_grasp_middle", {**_ABOUT_HELD, "pitch": (-0.5, 0.5)}, (1, 30), upright=True),
        loose_grip=True,
    ),
    "start_assembled": Strategy(
        held="assembled",
        gripper=_Gripper(
            "held", "held_grasp_middle", {**_ABOUT_HELD, "pitch": (-1.0, 1.0)}, (25, 35), tolerance=_SOLVED
        ),
        loose_grip=True,
    ),
    "start_near_assembled": Strategy(
        held="near_assembled",
        gripper=_Gripper(
            "held", "held_grasp_middle", {**_ABOUT_HELD, "pitch": (-1.0, 1.0)}, (25, 35), tolerance=_SOLVED
        ),
        loose_grip=False,
    ),
    "start_pick": Strategy(
        held="settled",
        gripper=_Gripper(
            "held",
            "held_grasp_middle",
            {**_GRASP, "z": (0.0, 0.01), "pitch": (-0.5, 0.5), "yaw": (-0.3, 0.3)},
            (25, 35),
            upright=True,
            tolerance=_SOLVED,
        ),
        loose_grip=False,
    ),
    "grasped_near_goal": Strategy("in_hand", _Gripper("fixed", "fixed_tip", "grasped_centered", (10, 20)), False),
    "start_grasped": Strategy("in_hand", _Gripper("fixed", "fixed_tip", "grasped", (10, 20)), False),
    "start_near_grasped": Strategy("in_hand", _Gripper("fixed", "fixed_tip", "grasped", (10, 20)), True),
}
"""MDP1's reset strategies (``reset_env_cfg``), by name, in its order."""


class _Proposer:
    """Place the scene of the worlds in a mask with each world's planned strategy, as MDP1's ``SCENE_RESET``."""

    def __init__(self, robot, fixed, held, board, env_origins: torch.Tensor, settle_steps: int):
        self.robot, self.fixed, self.held, self.board = robot, fixed, held, board
        self.device = str(robot.device)
        self.origins = env_origins
        self.geometry = variant_geometry(self.device)
        self.variants = fixed.mesh_variant_ids.torch.long()
        self.settle_steps = settle_steps
        self.hand = robot.find_bodies("panda_hand")[0][0]
        self.arm = robot.find_joints("panda_joint.*")[0]
        self.fingers = robot.find_joints("panda_finger.*")[0]
        self.ik = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
        # The held part's surface points, as MDP1's clearance check samples them, size the jaw opening.
        shim = SimpleNamespace(num_envs=robot.num_instances, device=self.device)
        self.held_points = _sample_variant_points(shim, held, 16384)
        self.settled: torch.Tensor | None = None

    # Writes.

    def _write_root(self, asset, ids: torch.Tensor, pose: torch.Tensor) -> None:
        asset.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        asset.write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros(len(ids), 6, device=self.device), env_ids=ids
        )

    def _reset_robot(self, ids: torch.Tensor) -> None:
        robot = self.robot
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch[ids], env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch[ids], env_ids=ids)

    # The scene around the parts.

    def place_board(self, ids: torch.Tensor) -> None:
        """MDP1's ``reset_variant_fixed_asset_uniform`` and ``reset_variant_board_under_fixed_asset``."""
        variants = self.variants[ids]
        board = self.board.data.default_root_pose.torch[ids].clone()
        board[:, :3] += self.origins[ids]
        nominal = _apply("board", self.geometry, variants, board)
        ranges = _ranges({"x": (0.075, 0.25), "y": (-0.25, 0.25), "yaw": (-3.14, 3.14)}, self.device)
        delta_p, delta_q = _uniform_pose(ranges, len(ids))
        fixed = torch.cat((nominal[:, :3] + delta_p, math_utils.quat_mul(nominal[:, 3:], delta_q)), -1)
        self._write_root(self.fixed, ids, fixed)
        self._write_root(self.board, ids, _remove("board", self.geometry, variants, fixed))

    # The held part.

    def drop(self, ids: torch.Tensor, z_range: tuple[float, float] = (0.015, 0.2)) -> None:
        """MDP1's ``reset_root_state_uniform`` of the held part above the table."""
        root = self.held.data.default_root_pose.torch[ids].clone()
        root[:, :3] += self.origins[ids]
        ranges = _ranges({**_HELD_DROP_RANGE, "z": z_range, "yaw": (-3.14, 3.14)}, self.device)
        delta_p, delta_q = _uniform_pose(ranges, len(ids))
        pose = torch.cat((root[:, :3] + delta_p, math_utils.quat_mul(root[:, 3:], delta_q)), -1)
        self._write_root(self.held, ids, pose)

    def assembled(self, ids: torch.Tensor, fractions: tuple[float, float] = (0.0, 1.0), noise=None) -> None:
        """MDP1's ``reset_variant_held_asset_on_fixed_asset``: along the insertion path of the fixed part."""
        variants = self.variants[ids]
        pos, quat = torch.empty(len(ids), 3, device=self.device), torch.empty(len(ids), 4, device=self.device)
        for v in variants.unique().tolist():
            rows = (variants == v).nonzero().flatten()
            pos[rows], quat[rows] = self.geometry.profiles[v].sample(fractions, len(rows), self.device)
        if noise is not None:
            noise_pos, noise_quat = noise(len(ids), self.device)
            pos, quat = pos + noise_pos, math_utils.quat_mul(noise_quat, quat)
        fixed = self.fixed.data.root_link_pose_w.torch[ids]
        pos, quat = math_utils.combine_frame_transforms(fixed[:, :3], fixed[:, 3:], pos, quat)
        pose = _remove_sampled_keypoint("held_align", self.geometry, variants, torch.cat((pos, quat), -1))
        self._write_root(self.held, ids, pose)

    def settled_pose(self, ids: torch.Tensor) -> None:
        """MDP1's ``sample_settled_asset_pose``: a resting pose of the world's held part, dropped once at startup."""
        if self.settled is None:
            self.settled = self._settle()
        variants = self.variants[ids]
        pool = self.settled[variants]
        pose = pool[torch.arange(len(ids), device=self.device), torch.randint(pool.shape[1], (len(ids),))].clone()
        pose[:, :3] += self.origins[ids]
        self._write_root(self.held, ids, pose)

    def _settle(self) -> torch.Tensor:
        """Drop the held part of every world onto the table with the other bodies lifted away, and keep where each
        comes to rest, pooled per variant: at least :data:`MIN_SETTLED_POSES` per variant, in as many drops."""
        sim = SimulationContext.instance()
        all_ids = torch.arange(len(self.variants), device=self.device)
        counts = torch.bincount(self.variants)
        rounds = math.ceil(MIN_SETTLED_POSES / int(counts.min()))
        parked = {asset: asset.data.root_link_pose_w.torch.clone() for asset in (self.fixed, self.board, self.robot)}
        for asset, pose in parked.items():
            lifted = pose.clone()
            lifted[:, 2] = self.origins[:, 2] + 5.0
            asset.write_root_link_pose_to_sim_index(root_pose=lifted, env_ids=all_ids)
        rests = []
        for _ in range(rounds):
            self.drop(all_ids, (0.03, 0.05))
            for _ in range(self.settle_steps):
                sim.step(render=False)
            rest = self.held.data.root_link_pose_w.torch.clone()
            rest[:, :3] -= self.origins
            rests.append(rest)
        for asset, pose in parked.items():
            asset.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=all_ids)
        rest = torch.stack(rests, 1)  # (worlds, rounds, 7)
        width = int(counts.max()) * rounds
        pools = torch.empty(len(counts), width, 7, device=self.device)
        for v in range(len(counts)):
            poses = rest[self.variants == v].flatten(0, 1)
            pools[v] = poses[torch.arange(width, device=self.device) % len(poses)]
        return pools

    def in_hand(self, ids: torch.Tensor) -> None:
        """MDP1's ``reset_variant_held_asset_in_gripper``: the held part's grasp point at the gripper's grasp frame."""
        hand = self.robot.data.body_link_pose_w.torch[ids, self.hand]
        grasp_p, grasp_q = GRASP_OFFSET.combine(hand[:, :3], hand[:, 3:])
        delta_p, delta_q = _uniform_pose(_ranges(_IN_HAND_RANGE, self.device), len(ids))
        grasp_p, grasp_q = math_utils.combine_frame_transforms(grasp_p, grasp_q, delta_p, delta_q)
        pose = _remove_sampled_keypoint(
            "held_grasp_point", self.geometry, self.variants[ids], torch.cat((grasp_p, grasp_q), -1)
        )
        self._write_root(self.held, ids, pose)

    # The gripper.

    def gripper_target(self, ids: torch.Tensor, gripper: _Gripper) -> torch.Tensor:
        """The hand pose ``(N, 7)`` in the robot's root frame that MDP1's ``reset_variant_end_effector_around_asset``
        samples about a part's keypoint."""
        robot, geometry, variants = self.robot, self.geometry, self.variants[ids]
        part = self.held if gripper.part == "held" else self.fixed
        keypoint = _apply(gripper.keypoint, geometry, variants, part.data.root_link_pose_w.torch[ids])
        if isinstance(gripper.pose_range, str):
            ranges = geometry.ranges[gripper.pose_range][variants]
        else:
            ranges = _ranges(gripper.pose_range, self.device)
        delta_p, delta_q = _uniform_pose(ranges, len(ids))
        root = robot.data.root_link_pose_w.torch[ids]
        root_p, root_q = root[:, :3], root[:, 3:]
        if gripper.keypoint == "held_grasp_middle" and not gripper.upright:
            hand_q = robot.data.body_link_pose_w.torch[ids, self.hand, 3:]
            gripper_q = math_utils.quat_mul(hand_q, GRASP_OFFSET.quat_t(self.device).expand(len(ids), -1))
            keypoint = self._closest_grasp_middle(ids, gripper_q)
        reference_q = keypoint[:, 3:]
        if gripper.upright:
            # The jaws close along the frame's y, so its x follows the part's long axis, its local z, flattened.
            reference_b = math_utils.quat_mul(math_utils.quat_inv(root_q), reference_q)
            axis_b = math_utils.quat_apply(
                reference_b, torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(len(ids), 3)
            )
            yaw = torch.atan2(axis_b[:, 1], axis_b[:, 0])
            zero = torch.zeros_like(yaw)
            reference_q = math_utils.quat_mul(root_q, math_utils.quat_from_euler_xyz(zero, zero, yaw))
        grasp_p, grasp_q = math_utils.combine_frame_transforms(keypoint[:, :3], reference_q, delta_p, delta_q)
        body_p, body_q = GRASP_OFFSET.subtract(grasp_p, grasp_q)
        return torch.cat(math_utils.subtract_frame_transforms(root_p, root_q, body_p, body_q), -1)

    def solve(
        self, ids: torch.Tensor, target: torch.Tensor, iterations: torch.Tensor, tolerance: torch.Tensor
    ) -> torch.Tensor:
        """Solve the arm of each world onto its hand ``target`` with ``iterations`` damped least-squares steps, as
        MDP1, and return whether it came within the position [m] and rotation [rad] ``tolerance``."""
        robot = self.robot
        root = robot.data.root_link_pose_w.torch[ids]
        root_p, root_q = root[:, :3], root[:, 3:]
        controller = DifferentialIKController(self.ik, len(ids), self.device)
        controller.set_command(target)
        rotation_inv = math_utils.matrix_from_quat(math_utils.quat_inv(root_q))
        limits = robot.data.joint_pos_limits.torch[ids][:, self.arm]
        jacobian_body = self.hand - 1 if robot.is_fixed_base else self.hand
        jacobian_joints = [j + robot.num_base_dofs for j in self.arm]
        for i in range(int(iterations.max())):
            hand = robot.data.body_link_pose_w.torch[ids, self.hand]
            current_p, current_q = math_utils.subtract_frame_transforms(root_p, root_q, hand[:, :3], hand[:, 3:])
            jacobian = robot.data.body_link_jacobian_w.torch[ids, jacobian_body][:, :, jacobian_joints]
            jacobian[:, :3] = rotation_inv @ jacobian[:, :3]
            jacobian[:, 3:] = rotation_inv @ jacobian[:, 3:]
            joint_pos = robot.data.joint_pos.torch[ids][:, self.arm]
            solution = controller.compute(current_p, current_q, jacobian, joint_pos)
            # A quarter step at a time, within the joint limits, as MDP1.
            step = torch.clamp(joint_pos + 0.25 * (solution - joint_pos), limits[..., 0], limits[..., 1])
            step = torch.where((iterations > i)[:, None], step, joint_pos)
            robot.write_joint_position_to_sim_index(position=step, joint_ids=self.arm, env_ids=ids)
        hand = robot.data.body_link_pose_w.torch[ids, self.hand]
        reached_p, reached_q = math_utils.subtract_frame_transforms(root_p, root_q, hand[:, :3], hand[:, 3:])
        position_error = (reached_p - target[:, :3]).norm(dim=-1)
        rotation_error = math_utils.quat_error_magnitude(reached_q, target[:, 3:])
        return (position_error < tolerance[:, 0]) & (rotation_error < tolerance[:, 1])

    def _closest_grasp_middle(self, ids: torch.Tensor, reference_q: torch.Tensor) -> torch.Tensor:
        """The equivalent grasp frame that needs the least rotation of the gripper."""
        poses = self.geometry.keypoints["held_grasp_middle"][0][self.variants[ids]]
        held = self.held.data.root_link_pose_w.torch[ids][:, None].expand(-1, poses.shape[1], -1)
        pos, quat = math_utils.combine_frame_transforms(held[..., :3], held[..., 3:], poses[..., :3], poses[..., 3:])
        best = (quat * reference_q[:, None]).sum(-1).abs().argmax(dim=1)
        rows = torch.arange(len(ids), device=self.device)
        return torch.cat((pos[rows, best], quat[rows, best]), -1)

    def grasp(self, ids: torch.Tensor, loose: bool) -> None:
        """MDP1's ``grasp_variant_held_asset``: open the jaws just wider than the part between them."""
        robot, held = self.robot, self.held
        hand = robot.data.body_link_pose_w.torch[ids, self.hand]
        grasp_p, grasp_q = GRASP_OFFSET.combine(hand[:, :3], hand[:, 3:])
        held_pose = held.data.root_link_pose_w.torch[ids]
        held_p, held_q = math_utils.subtract_frame_transforms(grasp_p, grasp_q, held_pose[:, :3], held_pose[:, 3:])
        points = self.held_points[self.variants[ids]]
        points = math_utils.transform_points(points, held_p, held_q)
        aperture = points[:, :, 1].abs().amax(dim=1, keepdim=True) * 1.05
        limits = robot.data.joint_pos_limits.torch[ids][:, self.fingers]
        minimum = aperture.clamp(min=limits[:, :, 0], max=limits[:, :, 1])
        position = minimum
        if loose:
            position = torch.lerp(minimum, limits[:, :, 1], torch.rand((len(ids), 1), device=self.device))
        robot.write_joint_position_to_sim_index(position=position, joint_ids=self.fingers, env_ids=ids)

    def __call__(self, ids: torch.Tensor, strategies: torch.Tensor) -> torch.Tensor:
        """Propose a state in the worlds ``ids`` with their ``strategies``; return where the gripper reached.

        The arms of all strategies solve together, each with the iteration count its strategy draws, as MDP1 draws one
        per strategy: the held part goes in place first where the gripper is placed about it, and into the gripper
        after the solve otherwise.
        """
        self._reset_robot(ids)
        self.place_board(ids)
        target = torch.empty(len(ids), 7, device=self.device)
        iterations = torch.zeros(len(ids), dtype=torch.long, device=self.device)
        tolerance = torch.full((len(ids), 2), float("inf"), device=self.device)
        drawn = []
        for index, strategy in enumerate(STRATEGIES.values()):
            rows = (strategies == index).nonzero().flatten()
            if not len(rows):
                continue
            sub, gripper = ids[rows], strategy.gripper
            drawn.append((sub, strategy))
            if strategy.held == "drop":
                self.drop(sub)
            elif strategy.held == "assembled":
                self.assembled(sub)
            elif strategy.held == "near_assembled":
                self.assembled(sub, (1.0, 1.1), _NEAR_ASSEMBLED_NOISE)
            elif strategy.held == "settled":
                self.settled_pose(sub)
            target[rows] = self.gripper_target(sub, gripper)
            iterations[rows] = int(torch.randint(gripper.iterations[0], gripper.iterations[1] + 1, (1,)))
            if gripper.tolerance is not None:
                tolerance[rows] = torch.tensor(gripper.tolerance, device=self.device)
        reached = self.solve(ids, target, iterations, tolerance)
        for sub, strategy in drawn:
            if strategy.held == "in_hand":
                self.in_hand(sub)
            self.grasp(sub, strategy.loose_grip)
        return reached


def _propose(
    mask: torch.Tensor,
    robot,
    fixed,
    held,
    board,
    env_origins: torch.Tensor,
    strategy: torch.Tensor,
    missed: torch.Tensor,
    cache: dict,
    *,
    num_settle_steps: int,
    decimation: int,
) -> None:
    if "proposer" not in cache:
        handles_decimation = SimulationContext.instance().physics_manager.handles_decimation()
        settle_steps = num_settle_steps * (1 if handles_decimation else decimation)
        cache["proposer"] = _Proposer(robot, fixed, held, board, env_origins, settle_steps)
    ids = mask.nonzero().flatten()
    missed[ids] = (~cache["proposer"](ids, strategy[ids].long())).float()


propose = Term(
    torch=_propose,
    state={"strategy": State(persistent=True), "missed": State(persistent=True)},
    capturable=False,
)
"""Propose a reset state in every world with the strategy in its ``strategy`` state, an index of :data:`STRATEGIES`.

Its ``missed`` state is 1 where the gripper did not reach its target within the strategy's tolerance. The held parts
of ``start_pick`` rest where they came to rest after a drop, simulated once for ``num_settle_steps`` control steps.
"""


def _collides(robot, fixed, held, board, table, cache: dict) -> torch.Tensor:
    if "checks" not in cache:
        scene = {"robot": robot, "fixed_asset": fixed, "held_asset": held, "nistboard": board, "table": table}
        cache["shim"] = shim = SimpleNamespace(num_envs=robot.num_instances, device=str(robot.device), scene=scene)
        # MDP1's acceptance conditions: the held part clear of everything, the arm clear of the table, and the
        # robot clear of the board and the fixed part.
        checks = (
            (16384, -0.0005, SceneEntityCfg("held_asset"), ("fixed_asset", "robot", "nistboard", "table")),
            (
                8192,
                0.001,
                SceneEntityCfg("robot", body_names="panda_link[1-7]|panda_hand|panda_(left|right)finger"),
                ("table",),
            ),
            (8192, 0.001, SceneEntityCfg("robot"), ("nistboard", "fixed_asset")),
        )
        cache["checks"] = [
            CollisionAnalyzer(
                CollisionAnalyzerCfg(
                    num_points=points,
                    max_dist=0.5,
                    min_dist=distance,
                    asset_cfg=asset,
                    obstacle_cfgs=[SceneEntityCfg(name) for name in obstacles],
                ),
                shim,
            )
            for points, distance, asset, obstacles in checks
        ]
    ids = torch.arange(robot.num_instances, device=robot.device)
    clear = torch.ones(len(ids), dtype=torch.bool, device=robot.device)
    for check in cache["checks"]:
        clear &= check(cache["shim"], ids)
    return ~clear


collides = Term(torch=_collides, capturable=False)
"""Whether the held part, the arm, or the robot come closer to the other bodies than MDP1's acceptance conditions
allow, measured with signed distances from points sampled on their surfaces."""


@wp.func
def _not_finite(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    fixed_pose_w: wp.array(dtype=wp.transformf),
    held_pose_w: wp.array(dtype=wp.transformf),
) -> bool:
    total = float(0.0)
    for j in range(joint_pos.shape[1]):
        total += joint_pos[world, j] * 0.0
    for pose in range(2):
        transform = fixed_pose_w[world]
        if pose == 1:
            transform = held_pose_w[world]
        position, rotation = wp.transform_get_translation(transform), wp.transform_get_rotation(transform)
        total += wp.dot(position, position) * 0.0 + wp.dot(rotation, rotation) * 0.0
    # A NaN or infinite value anywhere turns the zero sum into a NaN.
    return not wp.isfinite(total)


not_finite = Term(warp=_not_finite)
"""Whether the robot's joint positions or the parts' poses are not finite."""


# The generator task.

robot = mdp2.Entity("robot")
fixed = mdp2.Entity("fixed_asset")
held = mdp2.Entity("held_asset")
board = mdp2.Entity("nistboard")
table = mdp2.Entity("table")
scene = mdp2.Entity("scene")

RESET_STATE_GENERATOR = mdp2.TaskCfg(
    events={
        "propose": mdp2.Event(
            propose,
            inputs={"env_origins": scene.env_origins},
            outputs={"robot": robot, "fixed": fixed, "held": held, "board": board},
            params={"num_settle_steps": 20, "decimation": 4},
        ),
    },
    terminations={
        "collides": mdp2.Termination(
            collides, inputs={"robot": robot, "fixed": fixed, "held": held, "board": board, "table": table}
        ),
        "missed": mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.term_state("events.propose", "missed")}),
        "out_of_bound": mdp2.Termination(
            nist.out_of_bound,
            inputs={"pose_w": held.root_link_pose_w, "env_origins": scene.env_origins},
            params={"lower": (0.05, -0.675, -0.05), "upper": (1.0, 0.675, 1.0)},
        ),
        "not_finite": mdp2.Termination(
            not_finite,
            inputs={
                "joint_pos": robot.joint_pos,
                "fixed_pose_w": fixed.root_link_pose_w,
                "held_pose_w": held.root_link_pose_w,
            },
        ),
    },
)
"""The task that generates reset states: its event proposes them with the planned strategies, and its terminations
reject the ones that MDP1's reset accumulator rejects."""


# The source of the reset states.


@dataclass
class FromStrategies:
    """Generate ``num_states_per_strategy`` reset states of each of ``strategies`` for every group with ``task``.

    Before each roll of the generator, each world plans the strategy its group needs most, as MDP1's accumulator
    fills its cells. The states of a group are ordered by strategy, ``num_states_per_strategy`` each.
    """

    task: mdp2.TaskCfg
    num_states_per_strategy: int
    strategies: tuple[str, ...] = tuple(STRATEGIES)
    max_rolls: int = 2000

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        device = ctx.rng.device
        num_worlds = ctx.num_worlds
        group = groups if groups is not None else torch.zeros(num_worlds, dtype=torch.long, device=device)
        num_groups, num_strategies, size = int(group.max()) + 1, len(self.strategies), self.num_states_per_strategy
        indices = torch.tensor([list(STRATEGIES).index(name) for name in self.strategies], device=device)
        generator = StateGenerator(self.task, ctx.scene_data, str(device), seed=int(ctx.rng[0]))
        plan = generator.state.arrays[mdp2.term_state("events.propose", "strategy")].torch
        origins = ctx.inputs.get("env_origins")
        poses = reset_states._world_poses(ctx) if origins is not None else set()
        fields = ctx.outputs

        harvest = {
            name: value.new_zeros(num_groups, num_strategies, size, *value.shape[1:]) for name, value in fields.items()
        }
        filled = torch.zeros(num_groups, num_strategies, dtype=torch.long, device=device)
        worlds = torch.arange(num_worlds, device=device)
        for _ in range(self.max_rolls):
            # Each world plans a strategy that its group still needs, the most needed most often.
            need = (size - filled).clamp(min=0)[group].float()
            need[need.sum(-1) == 0] = 1.0
            planned = torch.multinomial(need, 1).squeeze(-1)
            plan.copy_(indices[planned].float())
            accepted = generator.roll()
            take = worlds[accepted]
            cells = group[take] * num_strategies + planned[take]
            order = torch.argsort(cells, stable=True)
            take, cells = take[order], cells[order]
            first = torch.searchsorted(cells, cells)  # The first accepted world of each one's cell
            slot = filled.flatten()[cells] + torch.arange(len(take), device=device) - first
            keep = slot < size
            take, cells, slot = take[keep], cells[keep], slot[keep]
            members, strategies = cells // num_strategies, cells % num_strategies
            for name, value in fields.items():
                value = reset_states._minus_origin(value, origins) if name in poses else value
                harvest[name][members, strategies, slot] = value[take]
            filled += torch.bincount(cells, minlength=num_groups * num_strategies).view_as(filled)
            if (filled >= size).all():
                break
        else:
            missing = [(int(g), self.strategies[s]) for g, s in (filled < size).nonzero().tolist()]
            raise RuntimeError(f"Reset-state generation stalled after {self.max_rolls} rolls; unfilled: {missing}")
        harvest = {name: value.flatten(1, 2) for name, value in harvest.items()}
        return harvest if groups is not None else {name: value[0] for name, value in harvest.items()}


# The sampling score.


@wp.kernel
def _cell_scores(
    success_rate: wp.array(dtype=float),
    a: float,
    b: float,
    eps: float,
    states_per_cell: int,
    out: wp.array(dtype=float),
    cell_mass: wp.array(dtype=float),
):
    i = wp.tid()
    rate = wp.clamp(success_rate[i], 0.0, 1.0)
    score = wp.pow(rate, a - 1.0) * wp.pow(1.0 - rate, b - 1.0) + eps
    out[i] = score
    wp.atomic_add(cell_mass, i // states_per_cell, score)


@functools.cache
def _balance_kernel(num_groups: int, num_strategies: int) -> wp.Kernel:
    """A one-block kernel that fits the (group, strategy) cell masses to uniform marginals, as MDP1 balances its
    (assembly, reset label) cells, keeping their interaction, and writes each cell's scale."""

    def balance(cell_mass: wp.array2d(dtype=float), scale: wp.array2d(dtype=float)):
        mass = wp.tile_load(cell_mass, shape=(num_groups, num_strategies))
        fitted = mass
        for _ in range(4):
            # Each strategy's cells sum to 1 / num_strategies, then each group's to 1 / num_groups.
            strategy_sums = wp.tile_reshape(wp.tile_sum(fitted, axis=0), shape=(1, num_strategies))
            strategy_sums = wp.tile_broadcast(strategy_sums, shape=(num_groups, num_strategies))
            fitted = wp.tile_map(wp.div, fitted, strategy_sums * float(num_strategies))
            group_sums = wp.tile_reshape(wp.tile_sum(fitted, axis=1), shape=(num_groups, 1))
            group_sums = wp.tile_broadcast(group_sums, shape=(num_groups, num_strategies))
            fitted = wp.tile_map(wp.div, fitted, group_sums * float(num_groups))
        wp.tile_store(scale, wp.tile_map(wp.div, fitted, mass))

    return wp.kernel(balance, module="unique")


@wp.kernel
def _scale_by_cell(scale: wp.array(dtype=float), states_per_cell: int, out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] *= scale[i // states_per_cell]


class BalancedBetaScore:
    """Score each state by MDP1's Beta kernel of its success rate, then balance the strategies over the groups.

    States must be laid out by group, then strategy, ``states_per_strategy`` each, as :class:`FromStrategies`
    orders them. Within a group and strategy, a state is drawn in proportion to its kernel plus ``eps``; the masses
    of the (strategy, group) cells are fitted so that every strategy and every group is drawn equally often.
    """

    def __init__(self, cfg: BalancedBetaScoreCfg):
        self.cfg = cfg
        self._a = 1.0 + cfg.kappa * cfg.target
        self._b = 1.0 + cfg.kappa * (1.0 - cfg.target)
        self._cells: tuple[wp.array, wp.array] | None = None

    def score(self, metrics, out: wp.array) -> None:
        cfg = self.cfg
        num_cells = out.shape[0] // cfg.states_per_strategy
        if self._cells is None:
            self._cells = tuple(wp.zeros(num_cells, dtype=float, device=out.device) for _ in range(2))
        mass, scale = self._cells
        mass.zero_()
        rates = metrics["success_rate"]
        wp.launch(
            _cell_scores,
            out.shape[0],
            [rates, self._a, self._b, cfg.eps, cfg.states_per_strategy],
            outputs=[out, mass],
            device=out.device,
        )
        num_groups = num_cells // cfg.num_strategies
        cells = (num_groups, cfg.num_strategies)
        wp.launch_tiled(
            _balance_kernel(*cells),
            dim=[1],
            inputs=[mass.reshape(cells)],
            outputs=[scale.reshape(cells)],
            block_dim=64,
            device=out.device,
        )
        wp.launch(_scale_by_cell, out.shape[0], [scale, cfg.states_per_strategy], outputs=[out], device=out.device)


@configclass
class BalancedBetaScoreCfg(SamplingScoreCfg):
    """Configuration of :class:`BalancedBetaScore`."""

    class_type: type | str = BalancedBetaScore
    target: float = 0.66
    """Success rate the kernel peaks at."""
    kappa: float = 1.0
    """Concentration of the kernel, ``r**(kappa * target) * (1 - r)**(kappa * (1 - target))``."""
    eps: float = 1e-3
    """Score added to every state, so that states far from the target are still drawn."""
    states_per_strategy: int = 64
    """States of each strategy in each group, as :class:`FromStrategies` generates them."""
    num_strategies: int = len(STRATEGIES)
    """Strategies of each group."""
