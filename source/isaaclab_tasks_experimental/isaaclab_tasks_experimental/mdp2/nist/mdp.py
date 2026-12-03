# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the NIST assembly task, the MDP2 counterparts of :mod:`isaaclab_tasks.contrib.nist.mdp`.

Each world assembles one variant for its whole life, the one the scene cloned into it, so every term looks its
geometry up by the world's variant in :attr:`VariantGeometry.table`, which the ``assembly`` quantity owns. Poses are
``wp.transformf`` with ``(x, y, z, w)`` quaternions.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import Implementation, State, Term, TermContext
from isaaclab_experimental.mdp2.rng import uniform

from isaaclab.managers import SceneEntityCfg
from isaaclab.sim import SimulationContext

from isaaclab_tasks.contrib.nist.mdp.observations import _sample_articulation_points, _sample_variant_points

from .geometry import NUM_VARIANTS, ROW, variant_geometry

# The assembly of each world.


def _init_assembly(ctx: TermContext) -> None:
    fixed_asset = ctx.entity("fixed_pose_w")
    ctx.state["variant"].copy_(fixed_asset.mesh_variant_ids.torch.float())
    ctx.state["table"].copy_(wp.to_torch(variant_geometry(str(fixed_asset.device)).table))


@wp.func
def _assembly(world: int, variant: wp.array(dtype=float)) -> float:
    return variant[world]


assembly = Term(
    warp=_assembly,
    state={
        "variant": State(persistent=True),
        "table": State(shape=(NUM_VARIANTS, ROW.WIDTH), persistent=True),
    },
    init=_init_assembly,
)
"""The assembly variant of each world, the index of its fixed and held asset pair, bound to ``fixed_pose_w``.

Its state ``table`` holds the geometry of every variant, a row of :data:`~.geometry.ROW` each.
"""


@wp.func
def _row_pose(table: wp.array2d(dtype=float), row: int, offset: int) -> wp.transformf:
    return wp.transformf(
        wp.vec3f(table[row, offset], table[row, offset + 1], table[row, offset + 2]),
        wp.quatf(table[row, offset + 3], table[row, offset + 4], table[row, offset + 5], table[row, offset + 6]),
    )


@wp.func
def _row_vec3(table: wp.array2d(dtype=float), row: int, offset: int) -> wp.vec3f:
    return wp.vec3f(table[row, offset], table[row, offset + 1], table[row, offset + 2])


@wp.func
def _rotation_score(q: wp.quatf, axis: wp.vec3f, free_twist: bool, included: wp.vec3f) -> float:
    """Squared error of the selected roll, pitch, and yaw after removing a free axial twist."""
    q = wp.normalize(q)
    vector = wp.vec3f(q[0], q[1], q[2])
    if free_twist:
        axial = wp.dot(vector, axis)
        twist_length = wp.sqrt(q[3] * q[3] + axial * axial)
        if twist_length > 0.0:
            vector = (q[3] * (vector - axial * axis) - axial * wp.cross(vector, axis)) / twist_length
            q = wp.quatf(vector[0], vector[1], vector[2], twist_length)
    x, y, z, w = q[0], q[1], q[2], q[3]
    roll, pitch, yaw = float(0.0), float(0.0), float(0.0)
    if included[0] != 0.0:
        roll = wp.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    if included[1] != 0.0:
        pitch = wp.asin(wp.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    if included[2] != 0.0:
        yaw = wp.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll * roll + pitch * pitch + yaw * yaw


@wp.struct
class _Insertion:
    """The held asset's insertion frame relative to its assembled pose, for the closest equivalent frame."""

    position: wp.vec3f
    rotation: wp.quatf


@wp.func
def _closest_insertion(
    table: wp.array2d(dtype=float), variant: int, fixed_pose: wp.transformf, held_pose: wp.transformf, observe: bool
) -> _Insertion:
    """Choose the equivalent insertion frame closest to the assembled pose, as MDP1's ``_evaluate_insertion``.

    An observation weighs position and rotation by the frame radius; success compares only the coordinates the
    variant checks, breaking ties by the position error.
    """
    mode = int(table[variant, ROW.MODE])
    goal = _row_pose(table, variant, ROW.ASSEMBLED)
    fixed_q = wp.transform_get_rotation(fixed_pose)
    goal_q = fixed_q * wp.transform_get_rotation(goal)
    delta = wp.transform_get_translation(held_pose) - wp.transform_get_translation(fixed_pose)
    delta -= wp.quat_rotate(fixed_q, wp.transform_get_translation(goal))
    local_p = wp.quat_rotate_inv(goal_q, delta)
    local_q = wp.quat_inverse(goal_q) * wp.transform_get_rotation(held_pose)

    axis = _row_vec3(table, variant, ROW.AXIS)
    position_axes = wp.vec3f(1.0)
    rotation_axes = wp.vec3f(1.0)
    seating = wp.vec3f(0.0)
    if not observe:
        position_axes = _row_vec3(table, variant, ROW.SUCCESS_AXES)
        rotation_axes = _row_vec3(table, variant, ROW.SUCCESS_AXES + 3)
        seating = wp.vec3f(0.0, 0.0, table[variant, ROW.SEATING_PLANE])
    partial_rotation = wp.dot(rotation_axes, rotation_axes) < 3.0
    best = _row_pose(table, variant, ROW.CANDIDATES)
    best_q = local_q * wp.transform_get_rotation(best)
    if mode > 0:
        best_score = float(-1.0e30)
        for j in range(int(table[variant, ROW.COUNT])):
            candidate = _row_pose(table, variant, ROW.CANDIDATES + 7 * j)
            q = local_q * wp.transform_get_rotation(candidate)
            score = float(0.0)
            if observe:
                # Mean squared displacement of +/- radius along each frame axis, relative to the goal.
                position = local_p + wp.quat_rotate(local_q, wp.transform_get_translation(candidate))
                unit_q = wp.normalize(q)
                rotation_distance = (8.0 / 3.0) * wp.max(0.0, 1.0 - unit_q[3] * unit_q[3])
                if mode >= 2:
                    cosine = wp.clamp(wp.dot(wp.quat_rotate(unit_q, axis), axis), -1.0, 1.0)
                    rotation_distance = (4.0 / 3.0) * (1.0 - cosine)
                radius = table[variant, ROW.FRAME_RADIUS]
                score = -wp.dot(position, position) - radius * radius * rotation_distance
            elif partial_rotation:
                score = -_rotation_score(q, axis, mode >= 2, rotation_axes)
            else:
                score = wp.abs(q[3])
                if mode >= 2:
                    score = wp.dot(wp.quat_rotate(q, axis), axis)
            better = score > best_score
            if not observe and wp.abs(score - best_score) <= 1.0e-12:
                position = local_p + wp.quat_rotate(local_q, wp.transform_get_translation(candidate))
                previous = local_p + wp.quat_rotate(local_q, wp.transform_get_translation(best))
                position = wp.cw_mul(position - seating, position_axes)
                previous = wp.cw_mul(previous - seating, position_axes)
                better = wp.dot(position, position) < wp.dot(previous, previous)
            if better:
                best_score = score
                best = candidate
                best_q = q
    result = _Insertion()
    result.position = local_p + wp.quat_rotate(local_q, wp.transform_get_translation(best))
    result.rotation = best_q
    return result


@wp.func
def _held_asset_in_fixed_asset_frame(
    world: int,
    element: int,
    fixed_pose_w: wp.array(dtype=wp.transformf),
    held_pose_w: wp.array(dtype=wp.transformf),
    variant: wp.array(dtype=float),
    table: wp.array2d(dtype=float),
) -> float:
    v = int(variant[world])
    insertion = _closest_insertion(table, v, fixed_pose_w[world], held_pose_w[world], True)
    q = insertion.rotation
    mode = int(table[v, ROW.MODE])
    if mode == 2:
        # A declared continuous axis removes the unobservable twist.
        axis = _row_vec3(table, v, ROW.AXIS)
        axial = axis * wp.dot(wp.vec3f(q[0], q[1], q[2]), axis)
        q = q * wp.quat_inverse(wp.normalize(wp.quatf(axial[0], axial[1], axial[2], q[3])))
    pose = _row_pose(table, v, ROW.ASSEMBLED_IN_TIP) * wp.transformf(insertion.position, q)
    q = wp.transform_get_rotation(pose)
    if q[3] < 0.0:
        q = -q
    if element < 3:
        return wp.transform_get_translation(pose)[element]
    return q[element - 3]


held_asset_in_fixed_asset_frame = Term(warp=_held_asset_in_fixed_asset_frame, shape=("worlds", 7))
"""Pose of the held asset's equivalent insertion frame closest to its assembled pose, in the fixed asset's tip
frame: position [m] and quaternion ``(x, y, z, w)`` with ``w >= 0``. A continuous axial symmetry removes the twist."""


@wp.func
def _success(
    world: int,
    fixed_pose_w: wp.array(dtype=wp.transformf),
    held_pose_w: wp.array(dtype=wp.transformf),
    variant: wp.array(dtype=float),
    table: wp.array2d(dtype=float),
    success_threshold: float,
    angle_threshold: float,
) -> float:
    v = int(variant[world])
    insertion = _closest_insertion(table, v, fixed_pose_w[world], held_pose_w[world], False)
    axis = _row_vec3(table, v, ROW.AXIS)
    position_axes = _row_vec3(table, v, ROW.SUCCESS_AXES)
    rotation_axes = _row_vec3(table, v, ROW.SUCCESS_AXES + 3)
    mode = int(table[v, ROW.MODE])
    q = insertion.rotation
    angle = float(0.0)
    if wp.dot(rotation_axes, rotation_axes) < 3.0:
        angle = wp.sqrt(_rotation_score(q, axis, mode >= 2, rotation_axes))
    elif mode <= 1:
        angle = 2.0 * wp.atan2(wp.length(wp.vec3f(q[0], q[1], q[2])), wp.abs(q[3]))
    else:
        rotated = wp.quat_rotate(q, axis)
        angle = wp.atan2(wp.length(wp.cross(rotated, axis)), wp.dot(rotated, axis))
    error = wp.cw_mul(insertion.position - wp.vec3f(0.0, 0.0, table[v, ROW.SEATING_PLANE]), position_axes)
    lateral = wp.length(wp.vec3f(error[0], error[1], 0.0))
    lateral_limit = table[v, ROW.LATERAL_LIMIT]
    minimum_depth = table[v, ROW.MINIMUM_DEPTH]
    # A seating face bounds the depth from both sides and makes the limits inclusive.
    aligned, centered, deep = bool(False), bool(False), bool(False)
    if wp.isfinite(minimum_depth):
        aligned = angle <= angle_threshold
        centered = lateral <= lateral_limit
        deep = error[2] >= minimum_depth and error[2] <= success_threshold
    else:
        aligned = angle < angle_threshold
        centered = lateral < lateral_limit
        deep = error[2] < success_threshold
    return wp.where(aligned and centered and deep, 1.0, 0.0)


success = Term(warp=_success)
"""1 where the held asset is seated on the fixed asset, else 0, as MDP1's ``variant_progress_context``: aligned within
``angle_threshold`` [rad], centered within the variant's lateral limit, and at most ``success_threshold`` [m] above
its seat."""


# Robot state.


@wp.func
def _body_velocity_b(
    world: int,
    element: int,
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    offset: wp.vec3f,
) -> float:
    body = body_ids[0]
    velocity = body_com_vel_w[world, body]
    linear = wp.spatial_top(velocity)
    angular = wp.spatial_bottom(velocity)
    linear += wp.cross(angular, wp.quat_rotate(wp.transform_get_rotation(body_link_pose_w[world, body]), offset))
    root_q = wp.transform_get_rotation(root_link_pose_w[world])
    if element < 3:
        return wp.quat_rotate_inv(root_q, linear)[element]
    return wp.quat_rotate_inv(root_q, angular)[element - 3]


body_velocity_b = Term(warp=_body_velocity_b, shape=("worlds", 6))
"""Linear [m/s] and angular [rad/s] velocity of a point at ``offset`` from the body of ``body_ids``, in the robot's
root frame. As in MDP1, the point moves with the body's center-of-mass velocity plus its angular velocity."""


@wp.func
def _joint_vel_out_of_limit(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    soft_joint_vel_limits: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    outside = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        if wp.abs(joint_vel[world, j]) > soft_joint_vel_limits[world, j]:
            outside = 1.0
    return outside


joint_vel_out_of_limit = Term(warp=_joint_vel_out_of_limit)
"""1 where a joint of ``joint_ids`` moves faster than its soft velocity limit, else 0."""


# Scene point cloud.


FIXED = wp.constant(-2)
HELD = wp.constant(-1)
"""The bodies of the parts' points in the ``bodies`` state of :data:`scene_point_cloud_b`; robot points hold their
body index."""


def _init_scene_points(
    ctx: TermContext, *, num_points: int, fixed_points: int, held_points: int, robot_points: int
) -> None:
    if num_points != fixed_points + held_points + robot_points:
        raise ValueError("num_points must be the sum of fixed_points, held_points, and robot_points.")
    fixed_asset, held_asset, robot = (ctx.entity(name) for name in ("fixed_pose_w", "held_pose_w", "body_link_pose_w"))
    shim = SimpleNamespace(num_envs=robot.num_instances, device=robot.device)
    robot_local, robot_bodies = _sample_articulation_points(shim, robot, SceneEntityCfg("robot"), robot_points)
    ctx.state["points"].copy_(
        torch.cat(
            (
                _sample_variant_points(shim, fixed_asset, fixed_points),
                _sample_variant_points(shim, held_asset, held_points),
                robot_local.expand(NUM_VARIANTS, -1, -1),
            ),
            dim=1,
        )
    )
    ctx.state["bodies"].copy_(
        torch.cat((torch.full((fixed_points,), FIXED), torch.full((held_points,), HELD), robot_bodies.cpu()))
    )


@wp.func
def _scene_point_cloud_b(
    world: int,
    point: int,
    axis: int,
    fixed_pose_w: wp.array(dtype=wp.transformf),
    held_pose_w: wp.array(dtype=wp.transformf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    variant: wp.array(dtype=float),
    points: wp.array3d(dtype=float),
    bodies: wp.array(dtype=float),
) -> float:
    v = int(variant[world])
    body = int(bodies[point])
    pose = fixed_pose_w[world]
    if body == HELD:
        pose = held_pose_w[world]
    elif body >= 0:
        pose = body_link_pose_w[world, body]
    point_w = wp.transform_point(pose, wp.vec3f(points[v, point, 0], points[v, point, 1], points[v, point, 2]))
    root = root_link_pose_w[world]
    return wp.quat_rotate_inv(wp.transform_get_rotation(root), point_w - wp.transform_get_translation(root))[axis]


scene_point_cloud_b = Term(
    warp=_scene_point_cloud_b,
    shape=("worlds", "num_points", 3),
    state={
        "points": State(shape=(NUM_VARIANTS, "num_points", 3), persistent=True),
        "bodies": State(shape=("num_points",), persistent=True),
    },
    init=_init_scene_points,
)
"""Surface points [m] of the fixed part, the held part, and the robot, in that order, in the robot's root frame.

``num_points`` is the sum of ``fixed_points``, ``held_points``, and ``robot_points``, sampled once, as MDP1 samples
them, from the collision shapes of each variant's parts and of the robot's bodies. The worlds share the tables of
points, ``(variants, num_points, 3)`` in their bodies' frames, small enough to stay in cache.
"""


# Rewards.


@wp.func
def _action_l2_clamped(world: int, actions: wp.array2d(dtype=float)) -> float:
    total = float(0.0)
    for k in range(actions.shape[1]):
        total += actions[world, k] * actions[world, k]
    return wp.min(total, 5000.0)


action_l2_clamped = Term(warp=_action_l2_clamped)
"""Sum of the squared actions, at most 5000, bound to ``mdp2.last_action``."""


@wp.func
def _action_rate_l2_clamped(
    world: int, actions: wp.array2d(dtype=float), previous_actions: wp.array2d(dtype=float)
) -> float:
    total = float(0.0)
    for k in range(actions.shape[1]):
        change = actions[world, k] - previous_actions[world, k]
        total += change * change
    return wp.min(total, 5000.0)


@wp.func
def _remember_actions(world: int, actions: wp.array2d(dtype=float), previous_actions: wp.array2d(dtype=float)):
    for k in range(actions.shape[1]):
        previous_actions[world, k] = actions[world, k]


action_rate_l2_clamped = Term(
    warp=Implementation(compute=_action_rate_l2_clamped, update=_remember_actions),
    state={"previous_actions": State(("worlds", "actions"))},
)
"""Sum of the squared changes of the actions since the previous step, at most 5000, bound to ``mdp2.last_action``.
The previous actions are zero at the start of an episode, as MDP1's."""


# Terminations.


@wp.func
def _out_of_bound(
    world: int,
    pose_w: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    lower: wp.vec3f,
    upper: wp.vec3f,
) -> bool:
    position = wp.transform_get_translation(pose_w[world]) - env_origins[world]
    outside = bool(False)
    for i in range(3):
        # Written so that a NaN position is outside.
        outside = outside or not (position[i] >= lower[i] and position[i] <= upper[i])
    return outside


out_of_bound = Term(warp=_out_of_bound)
"""Whether an asset's root position relative to its world's origin leaves the box from ``lower`` to ``upper`` [m], or
is not finite."""


@wp.func
def _pair_force_above(world: int, force_matrix_w: wp.array3d(dtype=wp.vec3f), threshold: float) -> bool:
    above = bool(False)
    for body in range(force_matrix_w.shape[1]):
        for other in range(force_matrix_w.shape[2]):
            above = above or wp.length_sq(force_matrix_w[world, body, other]) > threshold * threshold
    return above


pair_force_above = Term(warp=_pair_force_above)
"""Whether a contact force between a sensor body and a filter body exceeds ``threshold`` [N], bound to a sensor's
``force_matrix_w``.

The held part's force against the fixed part says how hard it drives the thread, which the gripper holding it does not
mask, as the net force would."""


def _solver_fault(cache: dict) -> torch.Tensor:
    if "faults" not in cache:
        backend = SimulationContext.instance().backend_manager.backend
        cache["backend"] = backend
        cache["faults"] = wp.zeros(backend.model.world_count, dtype=wp.bool, device=backend.device)
        cache["values"] = torch.zeros(backend.model.world_count, device=wp.device_to_torch(backend.device))
    backend, faults = cache["backend"], cache["faults"]
    # Newton caches this query per state timestamp on the host, which a CUDA graph would freeze: scan every step.
    faults.zero_()
    backend.solver_ops.mark_non_finite_worlds(backend.state_0, faults)
    return cache["values"].copy_(wp.to_torch(faults))


solver_fault = Term(torch=_solver_fault)
"""1 in worlds whose simulation or solver state is not finite, else 0, as the Newton backend's fault check."""


def zero_faulted_rewards(env) -> None:
    """A step stage, after the rewards, that zeros the reward of worlds whose solver faulted, as MDP1's
    ``zero_reward_on_solver_reset``: their reward terms read state that is not finite."""
    faults = env.state.arrays[mdp2.quantities.solver_fault].torch
    env.transition.rewards.torch.masked_fill_(faults > 0.5, 0.0)


# Startup randomization of the parts.


def _randomize_variant_properties(
    mask: torch.Tensor,
    rng: torch.Tensor,
    fixed,
    held,
    *,
    held_friction: tuple[float, float],
    fixed_friction: tuple[float, float],
    damping_ratio: tuple[float, float],
    restitution: tuple[float, float],
    mass_scale: tuple[float, float],
    com_offset: tuple[float, float],
    acrylic_variants: tuple[int, ...],
    acrylic_friction: tuple[float, float],
) -> None:
    from newton import ModelFlags  # noqa: PLC0415

    manager = SimulationContext.instance().backend_manager
    model = manager.backend.model
    env_ids = mask.nonzero().squeeze(-1)
    offset = 0
    for asset, friction_range in ((fixed, fixed_friction), (held, held_friction)):
        view = asset._root_view
        stiffness = wp.to_torch(view.get_attribute("shape_material_ke", model)[:, 0])
        friction = wp.to_torch(view.get_attribute("shape_material_mu", model)[:, 0])
        damping = wp.to_torch(view.get_attribute("shape_material_kd", model)[:, 0])
        bounce = wp.to_torch(view.get_attribute("shape_material_restitution", model)[:, 0])
        shape = (friction.shape[1],)
        samples = []
        for low, high in (friction_range, damping_ratio, restitution):
            samples.append(uniform(rng, low, high, shape, offset=offset)[env_ids])
            offset += shape[0]
        if asset is fixed:
            acrylic = uniform(rng, *acrylic_friction, shape, offset=offset)[env_ids]
            offset += shape[0]
            variant = fixed.mesh_variant_ids.torch[env_ids].long()
            is_acrylic = torch.isin(variant, torch.tensor(acrylic_variants, device=mask.device))
            samples[0] = torch.where(is_acrylic[:, None], acrylic, samples[0])
        friction[env_ids] = samples[0]
        damping[env_ids] = 2.0 * samples[1] * stiffness[env_ids].sqrt()
        bounce[env_ids] = samples[2]
    manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    # The held part's mass, with its inertia, scales log-uniformly, and its center of mass moves.
    low, high = math.log(mass_scale[0]), math.log(mass_scale[1])
    scale = uniform(rng, low, high, offset=offset)[env_ids].exp()[:, None]
    shift = uniform(rng, *com_offset, (3,), offset=offset + 1)[env_ids][:, None]
    body = torch.zeros(1, dtype=torch.long, device=mask.device)
    held.set_masses_index(masses=held.data.body_mass.torch[env_ids][:, body] * scale, body_ids=body, env_ids=env_ids)
    inertia = held.data.body_inertia.torch[env_ids][:, body] * scale[..., None]
    held.set_inertias_index(inertias=inertia, body_ids=body, env_ids=env_ids)
    com = held.data.body_com_pos_b.torch[env_ids][:, body] + shift
    held.set_coms_index(coms=com, body_ids=body, env_ids=env_ids)


randomize_variant_properties = Term(torch=_randomize_variant_properties, random=True, capturable=False)
"""Draw the contact properties of the fixed and held parts and the held part's mass and center of mass, per world.

Friction per shape uniformly in ``fixed_friction`` and ``held_friction``, or ``acrylic_friction`` for the fixed parts
of ``acrylic_variants``; damping as a ``damping_ratio`` of critical damping; the held part's mass and inertia scaled
log-uniformly in ``mass_scale``; and its center of mass offset uniformly in ``com_offset`` [m] per axis.
"""
