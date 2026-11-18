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

import math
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
from ..assembly_variants import ASSEMBLY_VARIANTS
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


# Nominal lower/upper collision face-center heights in each nut's authored root [m].
# These differ from the legacy alignment keypoints, especially for M16.
_NUT_FACE_HEIGHTS = {
    "nut_thread_m4": (0.004810, 0.008017),
    "nut_thread_m8": (0.009338, 0.015842),
    "nut_thread_m12": (0.012987, 0.023012),
    "nut_thread_m16": (0.012656, 0.025656),
}


class SymmetricVariantProgress(variant_progress_context):
    """Evaluate equivalent insertion ends with the existing binary tolerances.

    Reverse the alignment frame and translate its endpoint together. Merely
    accepting an upside-down orientation would still measure the wrong end's
    depth. Reward, termination and diagnostics share this progress context.

    Optional ``nut_seating`` measures the lower face center with either face
    down, ignoring yaw. Its target plane is the assembled frame plus the
    nominal lower face height minus the legacy alignment height. The signed
    gap must lie in ``[-nut_penetration_tolerance, success_threshold]`` [m].
    This preserves the reference experiment's legacy-depth plane; it does not
    measure bolt-head contact, thread engagement, or mesh penetration.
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
        self._nut_seating = cfg.params.get("nut_seating", False)
        if self._nut_seating:
            self._nut_position_tolerance = float(cfg.params.get("nut_position_tolerance", 0.0005))
            self._nut_penetration_tolerance = float(cfg.params.get("nut_penetration_tolerance", 0.0005))
            if (
                not math.isfinite(self._nut_position_tolerance)
                or self._nut_position_tolerance <= 0.0
                or not math.isfinite(self._nut_penetration_tolerance)
                or self._nut_penetration_tolerance < 0.0
                or not math.isfinite(self.success_threshold)
                or self.success_threshold < 0.0
            ):
                raise ValueError("Nut seating requires finite, positive position and nonnegative depth tolerances.")
            self._nut_mask = torch.tensor([v.name in _NUT_FACE_HEIGHTS for v in ASSEMBLY_VARIANTS], device=env.device)
            self._nut_geometry = torch.tensor(
                [(*_NUT_FACE_HEIGHTS.get(v.name, (0.0, 0.0)), v.held_align.pos[2]) for v in ASSEMBLY_VARIANTS],
                device=env.device,
            )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        success_threshold: float,
        held_asset_cfg: SceneEntityCfg,
        fixed_asset_cfg: SceneEntityCfg,
        variant_context: str = "assembly_variants",
        nut_seating: bool = False,
        nut_position_tolerance: float = 0.0005,
        nut_penetration_tolerance: float = 0.0005,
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
        self._update(env, held_pose, fixed_pose)
        if self._nut_seating:
            position, quat = math_utils.subtract_frame_transforms(
                *fixed_pose, self.held_asset.data.root_pos_w.torch, self.held_asset.data.root_quat_w.torch
            )
            axis = quat_apply(quat, self.axis)
            geometry = self._nut_geometry[ids]
            face_height = torch.where(axis[:, 2] >= 0, geometry[:, 0], geometry[:, 1])
            face = position + face_height[:, None] * axis
            gap = face[:, 2] - (geometry[:, 0] - geometry[:, 2])
            lateral = face[:, :2].norm(dim=-1)
            tilt = axis[:, 2].abs().clamp(max=1.0).acos()
            nuts = self._nut_mask[ids]
            self.xy_distance.copy_(torch.where(nuts, lateral, self.xy_distance))
            self.z_distance.copy_(torch.where(nuts, gap, self.z_distance))
            self.euler_xy_diff.copy_(torch.where(nuts, tilt, self.euler_xy_diff))
            self.position_centered.copy_(
                torch.where(nuts, lateral <= self._nut_position_tolerance, self.position_centered)
            )
            seated = (gap >= -self._nut_penetration_tolerance) & (gap <= self.success_threshold)
            self.z_distance_reached.copy_(torch.where(nuts, seated, self.z_distance_reached))
            self.orientation_aligned.copy_(torch.where(nuts, tilt <= 0.025, self.orientation_aligned))
            self.is_success.copy_(self.position_centered & self.z_distance_reached & self.orientation_aligned)
        return self.dummy_false_tensor
