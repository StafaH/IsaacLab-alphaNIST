# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain-agnostic termination terms shared across terrain and factory tasks.

The generic watchdog here:

- :func:`out_of_bound` — env-origin-relative AABB containment check on a rigid
  asset's root position. Replaces the absolute-z ``root_height_below_minimum``
  used by terrain (which doesn't generalize to non-zero spawn heights) and
  generalizes the manipulation-side held-asset bounds check. :func:`in_bound`
  is its reset-acceptance counterpart, shaped for the acceptance-condition
  contract of :class:`~isaaclab_tasks.contrib.nist.utils.reset_accumulator`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTermCfg
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_apply_inverse

from .. import assembly_keypoints as keypoints
from ..assembly_keypoints import Offset
from ..assembly_profile import AssemblyProfile
from ..assembly_profile_cfg import AssemblyProfileCfg
from ..assembly_variants import ASSEMBLY_VARIANTS, INSERTION_SYMMETRIES, NUT_FACE_HEIGHTS
from .assembly_variants import assembly_variant_context

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def out_of_bound(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    in_bound_range: dict[str, tuple[float, float]] = {},
) -> torch.Tensor:
    """Fire when the asset's env-relative root position leaves the AABB.

    Args:
        env: The environment.
        asset_cfg: The asset to track. Defaults to the ``"robot"`` scene entity.
        in_bound_range: Per-axis ``(min, max)`` bounds in env-local frame. Axes
            absent from the dict default to ``(0.0, 0.0)`` — i.e. nothing
            allowed — so callers should specify every axis they care about.

    Note: env-origin-relative, not absolute-world. For terrain envs whose
    spawn z varies with the terrain mesh, this remains correct because the
    env origin tracks the spawn cell.
    """
    object: RigidObject = env.scene[asset_cfg.name]
    range_list = [in_bound_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device=env.device)

    object_pos_local = wp.to_torch(object.data.root_pos_w) - env.scene.env_origins
    return ((object_pos_local < ranges[:, 0]) | (object_pos_local > ranges[:, 1])).any(dim=1)


def in_bound(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    in_bound_range: dict[str, tuple[float, float]] = {},
) -> torch.Tensor:
    """Negation of :func:`out_of_bound` over ``env_ids``, shaped for reset acceptance."""
    return ~out_of_bound(env, asset_cfg, in_bound_range)[env_ids]


class _ProgressContextBase(ManagerTermBase):
    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.held_asset: Articulation | RigidObject = env.scene[cfg.params.get("held_asset_cfg").name]  # type: ignore
        self.fixed_asset: Articulation | RigidObject = env.scene[cfg.params.get("fixed_asset_cfg").name]  # type: ignore
        self.success_threshold: float = cfg.params.get("success_threshold")  # type: ignore
        self.orientation_aligned = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)
        self.position_centered = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)
        self.z_distance_reached = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)
        self.is_success = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)
        self.euler_xy_diff = torch.zeros((env.num_envs), device=env.device)
        self.xy_distance = torch.zeros((env.num_envs), device=env.device)
        self.z_distance = torch.zeros((env.num_envs), device=env.device)
        self.dummy_false_tensor = torch.zeros((env.num_envs), dtype=torch.bool, device=env.device)

    def _update(
        self,
        env: ManagerBasedRLEnv,
        held_pose: tuple[torch.Tensor, torch.Tensor],
        fixed_pose: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        position, quat = math_utils.subtract_frame_transforms(*fixed_pose, *held_pose)
        e_x, e_y, _ = math_utils.euler_xyz_from_quat(quat)
        self.euler_xy_diff[:] = math_utils.wrap_to_pi(e_x).abs() + math_utils.wrap_to_pi(e_y).abs()
        self.xy_distance[:] = torch.norm(position[:, :2], dim=1)
        self.z_distance[:] = position[:, 2]
        self.orientation_aligned[:] = self.euler_xy_diff < 0.025
        self.position_centered[:] = self.xy_distance < 0.0025
        self.z_distance_reached[:] = self.z_distance < self.success_threshold
        self.is_success[:] = self.orientation_aligned & self.position_centered & self.z_distance_reached
        env.extras["successes"] = self.is_success
        return self.dummy_false_tensor


class progress_context(_ProgressContextBase):
    """Track assembly progress for a static Factory asset pair."""

    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.held_asset_offset: Offset = cfg.params.get("held_asset_offset")  # type: ignore
        profile_cfg: AssemblyProfileCfg = cfg.params.get("assembly_profile")  # type: ignore
        self.profile: AssemblyProfile = profile_cfg.class_type(profile_cfg)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        success_threshold: float,
        held_asset_cfg: SceneEntityCfg,
        fixed_asset_cfg: SceneEntityCfg,
        held_asset_offset: Offset,
        assembly_profile: AssemblyProfileCfg,
    ) -> torch.Tensor:
        held_pose = self.held_asset_offset.apply(self.held_asset)
        fixed_pose = self.profile.assembled_offset.apply(self.fixed_asset)
        return self._update(env, held_pose, fixed_pose)


class variant_progress_context(_ProgressContextBase):
    """Track assembly progress using each environment's selected variant geometry."""

    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.variants = assembly_variant_context(env, cfg.params.get("variant_context", "assembly_variants"))

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        success_threshold: float,
        held_asset_cfg: SceneEntityCfg,
        fixed_asset_cfg: SceneEntityCfg,
        variant_context: str = "assembly_variants",
    ) -> torch.Tensor:
        held_pose = self.variants.apply("held_align", self.held_asset)
        fixed_pose = self.variants.apply("assembled", self.fixed_asset)
        return self._update(env, held_pose, fixed_pose)


def success_termination(env: ManagerBasedRLEnv, context: str = "progress_context") -> torch.Tensor:
    return env.termination_manager.get_term_cfg(context).func.is_success


def assembly_contact_force(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("assembly_contact"),
) -> torch.Tensor:
    """Terminate when the held asset drives the fixed asset harder than the contact can take.

    Reads the filtered pair force rather than the net force on the held asset: the
    net force is dominated by the gripper holding it, which says nothing about the
    thread. The threshold should sit below the load at which the contact settings
    in use let the held asset pass through -- screened with the nut/bolt tunneling
    example in Newton.

    This bounds force-driven penetration only. Tunneling that comes from too coarse
    a collision rate happens because the contact is never generated, so the force
    reads low exactly when it fails; pair this with a check that the held asset has
    not descended further than its screw phase allows.

    Args:
        threshold: Contact force magnitude that ends the episode [N].
        sensor_cfg: The filtered contact sensor on the held asset.

    Returns:
        Per-environment termination flags, shape ``(num_envs,)``.
    """
    # (N, sensors, filters, 3) -> largest pair force per environment
    forces = env.scene.sensors[sensor_cfg.name].data.force_matrix_w.torch
    return torch.linalg.norm(forces, dim=-1).flatten(start_dim=1).max(dim=1)[0] > threshold


def solver_reset_required(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate worlds whose MuJoCo state requires a reset."""
    return wp.to_torch(env.sim.backend_manager.backend.solver_ops.reset_required)


# End-for-end symmetry centers in held-asset root coordinates [m]. Gear hubs and
# connector ends are asymmetric. Axial yaw already remains free in base success.
END_FOR_END_CENTERS = {
    "nut_thread_m4": keypoints.NUT_M4.center_axis_middle.pos,
    "nut_thread_m8": keypoints.NUT_M8.center_axis_middle.pos,
    "nut_thread_m12": keypoints.NUT_M12.center_axis_middle.pos,
    # The M16 USD spans z=0.012655951..0.025655951; its legacy grasp point is off-center.
    "nut_thread_m16": (0.0, 0.0, 0.019155951),
    "rod_insert_4mm": keypoints.ROD_4MM.geometry_origin.pos,
    "rod_insert_8mm": keypoints.ROD_8MM.geometry_origin.pos,
    "rod_insert_12mm": keypoints.ROD_12MM.geometry_origin.pos,
    "rod_insert_16mm": keypoints.ROD_16MM.geometry_origin.pos,
    "peg_insert_4mm": keypoints.RECTANGULAR_PEG_4MM.geometry_origin.pos,
    "peg_insert_8mm": keypoints.RECTANGULAR_PEG_8MM.geometry_origin.pos,
    "peg_insert_12mm": keypoints.RECTANGULAR_PEG_12MM.geometry_origin.pos,
    "peg_insert_16mm": keypoints.RECTANGULAR_PEG_16MM.geometry_origin.pos,
}


class SymmetricVariantProgress(variant_progress_context):
    """Evaluate equivalent insertion ends with the existing binary tolerances.

    Reverse the alignment frame and translate its endpoint together. Merely
    accepting an upside-down orientation would still measure the wrong end's
    depth. Reward, termination and diagnostics share this progress context.
    """

    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        reversible, opposite_ends = [], []
        for variant in ASSEMBLY_VARIANTS:
            center = END_FOR_END_CENTERS.get(variant.name)
            reversible.append(center is not None)
            if center is None:
                opposite_ends.append(variant.held_align.pos)
            else:
                opposite_ends.append(tuple(2 * c - p for c, p in zip(center, variant.held_align.pos)))
        self.reversible = torch.tensor(reversible, device=env.device)
        self.opposite_ends = torch.tensor(opposite_ends, device=env.device)
        self.flip = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).expand(env.num_envs, -1)
        self.axis = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, -1)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        success_threshold: float,
        held_asset_cfg: SceneEntityCfg,
        fixed_asset_cfg: SceneEntityCfg,
        variant_context: str = "assembly_variants",
    ) -> torch.Tensor:
        held_pos, held_quat = self.variants.apply("held_align", self.held_asset)
        fixed_pose = self.variants.apply("assembled", self.fixed_asset)
        axis_in_goal = quat_apply_inverse(fixed_pose[1], quat_apply(held_quat, self.axis))
        ids = self.variants.variant_ids.long()
        reverse = self.reversible[ids] & (axis_in_goal[:, 2] < 0)
        opposite_pos, opposite_quat = combine_frame_transforms(
            self.held_asset.data.root_pos_w.torch,
            self.held_asset.data.root_quat_w.torch,
            self.opposite_ends[ids],
            self.flip,
        )
        held_pose = (
            torch.where(reverse[:, None], opposite_pos, held_pos),
            torch.where(reverse[:, None], opposite_quat, held_quat),
        )
        return self._update(env, held_pose, fixed_pose)


class KeypointVariantProgress(variant_progress_context):
    """Evaluate equivalent insertion keypoints and use the closest candidate's alignment and seating."""

    def __init__(self, cfg: DoneTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        poses, yaw_axes, axis_only, geometry = [], [], [], []
        for variant in ASSEMBLY_VARIANTS:
            offset = variant.held_align
            face_heights = NUT_FACE_HEIGHTS.get(variant.name)
            if face_heights is None:
                geometry.append((0.0, 0.0025, -float("inf")))
            else:
                lower, _ = face_heights
                geometry.append((lower - offset.pos[2], 0.0005, -0.0005))
                offset = offset.replace(pos=(*offset.pos[:2], lower))
            symmetry = INSERTION_SYMMETRIES.get(variant.name)
            origin, rotations = symmetry if symmetry is not None else (Offset(), ())
            free_axis = next((axis for axis, angles in rotations if not angles), None)
            poses.append(keypoints.symmetry_group(origin, offset, rotations))
            yaw_axes.append(free_axis or (0.0, 0.0, 1.0))
            axis_only.append(free_axis is not None)

        count = max(len(pose) for pose in poses)
        self.poses = torch.stack([torch.cat((pose, pose[:1].expand(count - len(pose), -1))) for pose in poses]).to(
            env.device
        )
        self.axes = torch.tensor(yaw_axes, device=env.device)
        self.axis_only = torch.tensor(axis_only, device=env.device)
        self.symmetric = torch.tensor([v.name in INSERTION_SYMMETRIES for v in ASSEMBLY_VARIANTS], device=env.device)
        self.geometry = torch.tensor(geometry, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        success_threshold: float,
        held_asset_cfg: SceneEntityCfg,
        fixed_asset_cfg: SceneEntityCfg,
        variant_context: str = "assembly_variants",
    ) -> torch.Tensor:
        ids = self.variants.variant_ids.long()
        poses = self.poses[ids]
        count = poses.shape[1]
        fixed_pose = self.variants.apply("assembled", self.fixed_asset)
        pos, quat = math_utils.subtract_frame_transforms(
            *fixed_pose, self.held_asset.data.root_pos_w.torch, self.held_asset.data.root_quat_w.torch
        )
        pos = pos[:, None].expand(-1, count, -1)
        quat = quat[:, None].expand(-1, count, -1)
        pos, quat = combine_frame_transforms(pos, quat, poses[..., :3], poses[..., 3:])
        axis = self.axes[ids, None].expand(-1, count, -1)
        rotated_axis = quat_apply(quat, axis)
        tilt = torch.atan2(torch.linalg.cross(rotated_axis, axis).norm(dim=-1), (rotated_axis * axis).sum(dim=-1))
        identity = torch.zeros_like(quat)
        identity[..., 3] = 1.0
        angle = math_utils.quat_error_magnitude(quat, identity)
        error = torch.where(self.axis_only[ids, None], tilt, angle)
        # Preserve the legacy roll/pitch acceptance for assets with no insertion symmetry configured.
        roll, pitch, _ = math_utils.euler_xyz_from_quat(quat[:, 0])
        legacy_error = math_utils.wrap_to_pi(roll).abs() + math_utils.wrap_to_pi(pitch).abs()
        error = torch.where(self.symmetric[ids, None], error, legacy_error[:, None])

        best = error.argmin(dim=1, keepdim=True)
        selected_pos = pos.gather(1, best[..., None].expand(-1, -1, 3)).squeeze(1)
        plane, lateral_limit, minimum_depth = self.geometry[ids].unbind(-1)
        self.euler_xy_diff.copy_(error.gather(1, best).squeeze(1))
        self.xy_distance.copy_(selected_pos[:, :2].norm(dim=-1))
        self.z_distance.copy_(selected_pos[:, 2] - plane)
        bounded = minimum_depth.isfinite()
        self.orientation_aligned.copy_(torch.where(bounded, self.euler_xy_diff <= 0.025, self.euler_xy_diff < 0.025))
        self.position_centered.copy_(
            torch.where(bounded, self.xy_distance <= lateral_limit, self.xy_distance < lateral_limit)
        )
        self.z_distance_reached.copy_(
            (self.z_distance >= minimum_depth)
            & torch.where(bounded, self.z_distance <= success_threshold, self.z_distance < success_threshold)
        )
        self.is_success.copy_(self.orientation_aligned & self.position_centered & self.z_distance_reached)
        env.extras["successes"] = self.is_success
        return self.dummy_false_tensor
