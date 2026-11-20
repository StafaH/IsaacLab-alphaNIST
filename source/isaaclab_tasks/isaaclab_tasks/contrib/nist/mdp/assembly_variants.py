# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime state for reset-selectable assembly variants."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from ..assembly_keypoints import KeyPointCfg, SymmetryOffsets
from ..assembly_profile import AssemblyProfile
from ..assembly_profile_cfg import DiscreteYawCfg
from ..assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from ..utils.pose_offset import Offset


_OFFSET_NAMES = ("board", "fixed_tip", "held_align", "held_grasp_point", "held_grasp_middle", "assembled")
_RANGE_NAMES = ("grasped", "grasped_centered")
_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


class AssemblyVariantContext(ManagerTermBase):
    """Own the per-environment assembly index and its packed task geometry."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        names: tuple[str, ...] = cfg.params["variant_names"]
        if names != ASSEMBLY_VARIANT_NAMES:
            raise ValueError("Scene and assembly variant order differ.")

        self.use_symmetry = cfg.params.get("use_symmetry", False)
        self.variant_names = names
        self.fixed_asset: RigidObject = env.scene[cfg.params["fixed_asset_cfg"].name]
        self.held_asset: RigidObject = env.scene[cfg.params["held_asset_cfg"].name]
        self.num_variants = len(ASSEMBLY_VARIANTS)
        for name, asset in (("fixed", self.fixed_asset), ("held", self.held_asset)):
            if asset.num_mesh_variants != self.num_variants:
                raise ValueError(f"{name!s} mesh bank does not match the assembly catalog.")

        offsets = []
        for variant in ASSEMBLY_VARIANTS:
            offsets.append(
                [
                    variant.board_offset.pose,
                    variant.fixed_tip.pose,
                    variant.held_align.pose,
                    variant.held_grasp_point.pose,
                    variant.held_grasp_middle.pose,
                    AssemblyProfile(variant.profile).assembled_offset.pose,
                ]
            )
        self._offsets = torch.tensor(offsets, device=env.device)
        self._offsets_warp: wp.array(dtype=wp.transformf, ndim=2) | None = None
        pos, quat = self._offsets[..., :3], self._offsets[..., 3:]
        inv_quat = math_utils.quat_inv(quat.reshape(-1, 4)).view_as(quat)
        inv_pos = -math_utils.quat_apply(inv_quat.reshape(-1, 4), pos.reshape(-1, 3)).view_as(pos)
        self._inverse_offsets = torch.cat((inv_pos, inv_quat), dim=-1)

        self._ranges = (
            torch.tensor(
                [
                    [[variant.grasped_pose_range[axis], variant.grasped_pose_range_centered[axis]] for axis in _AXES]
                    for variant in ASSEMBLY_VARIANTS
                ],
                device=env.device,
            )
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        self._grasp_diameters = torch.tensor(
            [variant.held_grasp_diameter for variant in ASSEMBLY_VARIANTS], device=env.device
        )
        self._profiles = tuple(
            AssemblyProfile(
                variant.profile.replace(
                    segments=[
                        segment.replace(start_sampler=None)
                        if isinstance(segment.start_sampler, DiscreteYawCfg)
                        else segment
                        for segment in variant.profile.segments
                    ]
                )
                if self.use_symmetry
                else variant.profile
            )
            for variant in ASSEMBLY_VARIANTS
        )
        if self.use_symmetry:
            self._prepare_symmetry(env.device)
        self._next_variant_ids = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)

    @property
    def variant_ids(self) -> torch.Tensor:
        """Current assembly index for every environment."""
        return self.fixed_asset.mesh_variant_ids.torch

    @property
    def variant_ids_warp(self) -> wp.array(dtype=wp.int32):
        """Current assembly indices in Newton-native storage."""
        return self.fixed_asset.mesh_variant_ids.warp

    def offset_warp(self, offset: Offset | str) -> wp.array(dtype=wp.transformf):
        """Frame poses, with position [m] and quaternion xyzw, in mesh-variant order."""
        if not isinstance(offset, str):
            return wp.full(
                self.num_variants, wp.transformf(*offset.pose), dtype=wp.transformf, device=self.fixed_asset.device
            )
        if self._offsets_warp is None:
            self._offsets_warp = wp.from_torch(self._offsets, dtype=wp.transformf)
        return self._offsets_warp[:, _OFFSET_NAMES.index(offset)]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        fixed_asset_cfg: SceneEntityCfg,
        held_asset_cfg: SceneEntityCfg,
        variant_names: tuple[str, ...],
        use_symmetry: bool = False,
    ) -> None:
        self.select(env_ids)

    def select(self, env_ids: torch.Tensor | None) -> None:
        """Select one coherent fixed/held pair for each requested environment."""
        device = self.fixed_asset.device
        if env_ids is None:
            env_ids = torch.arange(self.fixed_asset.num_instances, device=device)
        variant_ids = self._next_variant_ids[env_ids]
        self.fixed_asset.write_mesh_variant_to_sim(variant_ids, env_ids)
        self.held_asset.write_mesh_variant_to_sim(variant_ids, env_ids)

    def prepare(self, variant_ids: torch.Tensor) -> None:
        """Set the assembly indices used by selection."""
        self._next_variant_ids.copy_(variant_ids)

    def _rows(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        ids = self.variant_ids if env_ids is None else self.variant_ids[env_ids]
        return ids.long()

    def combine(
        self, name: str, pos: torch.Tensor, quat: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compose a variant offset onto parent frames."""
        offset = self._offsets[self._rows(env_ids), _OFFSET_NAMES.index(name)]
        return math_utils.combine_frame_transforms(pos, quat, offset[:, :3], offset[:, 3:])

    def subtract(
        self, name: str, pos: torch.Tensor, quat: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Remove a variant offset from target frames."""
        offset = self._inverse_offsets[self._rows(env_ids), _OFFSET_NAMES.index(name)]
        return math_utils.combine_frame_transforms(pos, quat, offset[:, :3], offset[:, 3:])

    def apply(
        self, name: str, asset: RigidObject | Articulation, env_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform a variant offset through an asset root pose."""
        pos, quat = asset.data.root_pos_w.torch, asset.data.root_quat_w.torch
        if env_ids is not None:
            pos, quat = pos[env_ids], quat[env_ids]
        return self.combine(name, pos, quat, env_ids)

    def _prepare_symmetry(self, device: str) -> None:
        insertion, reset_insertions, grasps, grasp_middles = [], [], [], []
        axes, axial, symmetric = [], [], []
        for variant in ASSEMBLY_VARIANTS:
            entry = variant.insertion_keypoint.offsets[0]
            rotations = entry.axis_angles if isinstance(entry, SymmetryOffsets) else ()
            axis = next((axis for axis, angles in rotations if not angles), None)
            poses = variant.insertion_keypoint.offsets_group()
            insertion.append(poses)
            reset_poses = poses.clone()
            # Keep the original assembly path when sampling the authored end.
            if variant.seating_face_height is not None:
                reset_poses[:, 2] += variant.held_align.pos[2] - variant.seating_face_height
            reset_insertions.append(reset_poses)
            grasps.append(variant.grasp_keypoint.offsets_group())
            grasp = variant.grasp_keypoint.offsets[0]
            middle = variant.held_grasp_middle
            if isinstance(grasp, SymmetryOffsets):
                middle = grasp.replace(offset=middle)
            grasp_middles.append(KeyPointCfg(offsets=(middle,)).offsets_group())
            axes.append(axis or (0.0, 0.0, 1.0))
            axial.append(axis is not None)
            symmetric.append(bool(rotations))

        self.insertion_axes = torch.tensor(axes, device=device)
        self.axial_insertion = torch.tensor(axial, device=device)
        self.symmetric_insertion = torch.tensor(symmetric, device=device)
        self._strip_insertion_twist = torch.tensor(
            [variant.name.startswith("rod_insert_") for variant in ASSEMBLY_VARIANTS], device=device
        )
        self._keypoint_tables = {}
        for name, groups in (
            ("observation", insertion),
            ("held_align", reset_insertions),
            ("held_grasp_point", grasps),
            ("held_grasp_middle", grasp_middles),
        ):
            width = max(len(group) for group in groups)
            poses = torch.stack([torch.cat((group, group[:1].expand(width - len(group), -1))) for group in groups])
            counts = torch.tensor([len(group) for group in groups], device=device)
            self._keypoint_tables[name] = poses.to(device), counts

    def closest_insertion(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the selected insertion pose and angular error in the assembled frame."""
        ids = self._rows(None)
        candidates = self._keypoint_tables["observation"][0][ids]
        pos, quat = math_utils.subtract_frame_transforms(
            *self.apply("assembled", self.fixed_asset),
            self.held_asset.data.root_pos_w.torch,
            self.held_asset.data.root_quat_w.torch,
        )
        pos, quat = math_utils.combine_frame_transforms(
            pos[:, None].expand_as(candidates[..., :3]),
            quat[:, None].expand_as(candidates[..., 3:]),
            candidates[..., :3],
            candidates[..., 3:],
        )
        axis = self.insertion_axes[ids, None].expand_as(pos)
        rotated_axis = math_utils.quat_apply(quat, axis)
        tilt = torch.atan2(torch.linalg.cross(rotated_axis, axis).norm(dim=-1), (rotated_axis * axis).sum(dim=-1))
        full_angle = 2 * torch.atan2(quat[..., :3].norm(dim=-1), quat[..., 3].abs())
        errors = torch.where(self.axial_insertion[ids, None], tilt, full_angle)
        roll, pitch, _ = math_utils.euler_xyz_from_quat(quat[:, 0])
        legacy = math_utils.wrap_to_pi(roll).abs() + math_utils.wrap_to_pi(pitch).abs()
        errors = torch.where(self.symmetric_insertion[ids, None], errors, legacy[:, None])
        best = errors.argmin(dim=1, keepdim=True)
        return (
            pos.gather(1, best[..., None].expand(-1, -1, 3)).squeeze(1),
            quat.gather(1, best[..., None].expand(-1, -1, 4)).squeeze(1),
            errors.gather(1, best).squeeze(1),
        )

    def observe_insertion(self) -> torch.Tensor:
        """Observe the selected insertion frame relative to the fixed tip."""
        pos, quat, _ = self.closest_insertion()
        ids = self._rows(None)
        axis = self.insertion_axes[ids]
        twist = torch.cat((axis * (quat[:, :3] * axis).sum(dim=-1, keepdim=True), quat[:, 3:]), dim=-1)
        swing = math_utils.quat_mul(quat, math_utils.quat_conjugate(F.normalize(twist, dim=-1)))
        # Thread and tooth phase can still affect dynamics. Remove free twist only for round rods.
        quat = torch.where(self._strip_insertion_twist[ids, None], swing, quat)
        assembled_pos, assembled_quat = math_utils.subtract_frame_transforms(
            *self.apply("fixed_tip", self.fixed_asset), *self.apply("assembled", self.fixed_asset)
        )
        pos, quat = math_utils.combine_frame_transforms(assembled_pos, assembled_quat, pos, quat)
        return torch.cat((pos, math_utils.quat_unique(quat)), dim=-1)

    def closest_grasp_middle(
        self, reference_quat: torch.Tensor, env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose the grasp frame requiring the least rotation from the current gripper."""
        candidates = self._keypoint_tables["held_grasp_middle"][0][self._rows(env_ids)]
        pos, quat = self.held_asset.data.root_pos_w.torch[env_ids], self.held_asset.data.root_quat_w.torch[env_ids]
        pos, quat = math_utils.combine_frame_transforms(
            pos[:, None].expand_as(candidates[..., :3]),
            quat[:, None].expand_as(candidates[..., 3:]),
            candidates[..., :3],
            candidates[..., 3:],
        )
        rows = torch.arange(len(env_ids), device=pos.device)
        best = (quat * reference_quat[:, None]).sum(dim=-1).abs().argmax(dim=1)
        return pos[rows, best], quat[rows, best]

    def subtract_sampled_keypoint(
        self, name: str, pos: torch.Tensor, quat: torch.Tensor, env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve a root pose using one valid equivalent keypoint per reset environment."""
        if not self.use_symmetry:
            return self.subtract(name, pos, quat, env_ids)
        ids = self._rows(env_ids)
        poses, counts = self._keypoint_tables[name]
        choices = (torch.rand(len(env_ids), device=pos.device) * counts[ids]).long()
        selected = poses[ids, choices]
        inverse = math_utils.quat_inv(selected[:, 3:])
        return math_utils.combine_frame_transforms(pos, quat, -math_utils.quat_apply(inverse, selected[:, :3]), inverse)

    def pose_range(self, name: str, env_ids: torch.Tensor) -> torch.Tensor:
        """Return per-environment pose ranges in xyz/rpy order."""
        return self._ranges[self._rows(env_ids), _RANGE_NAMES.index(name)]

    def grasp_diameter(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return held-asset grasp diameters [m]."""
        return self._grasp_diameters[self._rows(env_ids)]

    def sample_profile(
        self, fraction_range: tuple[float, float], env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample every selected environment from its assembly profile."""
        ids = self._rows(env_ids)
        pos = torch.empty((len(env_ids), 3), device=env_ids.device)
        quat = torch.empty((len(env_ids), 4), device=env_ids.device)
        for index, profile in enumerate(self._profiles):
            rows = (ids == index).nonzero().flatten()
            if rows.numel() == 0:
                continue
            pos[rows], quat[rows] = profile.sample(fraction_range, rows.numel(), env_ids.device)
        return pos, quat

    def one_hot(self) -> torch.Tensor:
        """Return the current assembly identity as a one-hot tensor."""
        return F.one_hot(self.variant_ids.long(), num_classes=self.num_variants).float()


def assembly_variant_context(env: ManagerBasedRLEnv, name: str = "assembly_variants") -> AssemblyVariantContext:
    """Return the configured assembly context."""
    return env.event_manager.get_term_cfg(name).func


def select_assembly_variant(env: ManagerBasedRLEnv, env_ids: torch.Tensor, context: str = "assembly_variants") -> None:
    """Select matching fixed and held mesh variants."""
    assembly_variant_context(env, context).select(env_ids)


def assembly_variant_one_hot(env: ManagerBasedRLEnv, context: str = "assembly_variants") -> torch.Tensor:
    """Observe the active assembly pair."""
    return assembly_variant_context(env, context).one_hot()
