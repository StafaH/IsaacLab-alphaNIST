# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in symmetry-aware relative pose observations and insertion conditions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ObservationTermCfg, SceneEntityCfg, TerminationTermCfg

from ..assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from ..symmetry import (
    factory_symmetry,
    nut_seating_errors,
    symmetry_insertion_errors,
    symmetry_pose_candidates,
    symmetry_rotations,
)
from ..utils.pose_offset import Offset
from .observations import target_asset_pose_in_root_asset_frame
from .terminations import variant_progress_context

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


class symmetry_relative_pose(target_asset_pose_in_root_asset_frame):
    """Centered pose candidates with 6D rotations, using live mesh-variant indices."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv) -> None:
        if "target_asset_offset" in cfg.params:
            raise ValueError("symmetry_relative_pose uses authored held frames; do not supply target_asset_offset.")
        super().__init__(cfg, env)
        specs = [
            factory_symmetry(
                name,
                cfg.params.get("rod_axial_samples", 8),
                gear_symmetry=cfg.params.get("gear_symmetry", False),
                nut_symmetry=cfg.params.get("nut_symmetry"),
            )
            for name in ASSEMBLY_VARIANT_NAMES
        ]
        groups = [symmetry_rotations(spec, env.device) for spec in specs]
        count = max(len(group) for group in groups)
        self.centers = torch.tensor([spec.center for spec in specs], device=env.device)
        self.rotations = torch.eye(3, device=env.device).repeat(len(specs), count, 1, 1)
        self.mask = torch.zeros((len(specs), count), device=env.device)
        for i, group in enumerate(groups):
            self.rotations[i, : len(group)] = group
            self.mask[i, : len(group)] = 1.0
        self.held_asset = env.scene[cfg.params["target_asset_cfg"].name]

    def __call__(
        self,
        env: ManagerBasedEnv,
        target_asset_cfg: SceneEntityCfg,
        root_asset_cfg: SceneEntityCfg = SceneEntityCfg("fixed_asset"),
        target_asset_offset: Offset | str = Offset(),
        root_asset_offset: Offset | str = "fixed_tip",
        rod_axial_samples: int = 8,
        gear_symmetry: bool = False,
        nut_symmetry: str | None = None,
    ) -> torch.Tensor:
        """Return center [m], 6D rotation, validity candidates, shape (N, G, 10)."""
        raw = super().__call__(env, target_asset_cfg, root_asset_cfg, target_asset_offset, root_asset_offset)
        ids = self.held_asset.mesh_variant_ids.torch.long()
        return symmetry_pose_candidates(
            raw[:, :3],
            math_utils.matrix_from_quat(raw[:, 3:]),
            self.centers[ids],
            self.rotations[ids],
            self.mask[ids],
        )


class symmetry_progress_context(variant_progress_context):
    """Recognize equivalent rod/peg insertions and optional face-independent nut seating."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        specs = [factory_symmetry(name, rod_axial_samples=1) for name in ASSEMBLY_VARIANT_NAMES]
        groups = [symmetry_rotations(spec, env.device) for spec in specs]
        count = max(map(len, groups))
        self.centers = torch.tensor([spec.center for spec in specs], device=env.device)
        self.rotations = torch.eye(3, device=env.device).repeat(len(specs), count, 1, 1)
        self.mask = torch.zeros((len(specs), count), dtype=torch.bool, device=env.device)
        for i, group in enumerate(groups):
            self.rotations[i, : len(group)] = group
            self.mask[i, : len(group)] = True
        self.supported = torch.tensor([spec.insertion_success for spec in specs], device=env.device)
        self.continuous_axial = torch.tensor(
            [name.startswith("rod_insert_") and spec.reversible for name, spec in zip(ASSEMBLY_VARIANT_NAMES, specs)],
            device=env.device,
        )
        self.nut_seating_target = cfg.params.get("nut_seating_target")
        if self.nut_seating_target not in (None, "bolt_head", "legacy_depth"):
            raise ValueError("nut_seating_target must be None, 'bolt_head', or 'legacy_depth'.")
        if self.nut_seating_target is not None:
            self._root_offset = Offset()
            # Collision face bounds and bolt head plane [m].
            geometry = {
                "nut_thread_m4": (0.004810, 0.008017, 0.004),
                "nut_thread_m8": (0.009338, 0.015842, 0.008),
                "nut_thread_m12": (0.012987, 0.023012, 0.012),
                "nut_thread_m16": (0.012656, 0.025656, 0.010),
            }
            self.nut_mask = torch.tensor([name in geometry for name in ASSEMBLY_VARIANT_NAMES], device=env.device)
            self.nut_geometry = torch.tensor(
                [
                    (*geometry.get(variant.name, (0.0, 0.0, 0.0)), variant.held_align.pos[2])
                    for variant in ASSEMBLY_VARIANTS
                ],
                device=env.device,
            )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        success_threshold: float,
        held_asset_cfg: SceneEntityCfg,
        fixed_asset_cfg: SceneEntityCfg,
        variant_context: str = "assembly_variants",
        position_tolerance: float = 0.0025,
        orientation_tolerance: float = 0.025,
        nut_seating_target: str | None = None,
        nut_position_tolerance: float = 0.0005,
        nut_penetration_tolerance: float = 0.0005,
    ) -> torch.Tensor:
        """Update shared reward/termination flags with distances [m] and angles [rad].

        Nut seating is opt-in via ``nut_seating_target`` (``bolt_head`` or
        ``legacy_depth``). Position and penetration
        tolerances are in [m]. Nut success ignores yaw and accepts either face.
        The depth interval is [-nut_penetration_tolerance, success_threshold].
        """
        super().__call__(env, success_threshold, held_asset_cfg, fixed_asset_cfg, variant_context)
        ids = self.held_asset.mesh_variant_ids.torch.long()
        supported = self.supported[ids]
        # NIST rod/peg held_align is the authored root; other assets retain the parent result.
        position, quat = math_utils.subtract_frame_transforms(
            *self.variants.apply("assembled", self.fixed_asset),
            *self.variants.apply("held_align", self.held_asset),
        )
        errors = symmetry_insertion_errors(
            position,
            math_utils.matrix_from_quat(quat),
            self.centers[ids],
            self.rotations[ids],
            self.mask[ids],
            self.continuous_axial[ids],
            position_tolerance,
            orientation_tolerance,
            success_threshold,
        )
        self.xy_distance[supported] = errors[supported, 0]
        self.z_distance[supported] = errors[supported, 1]
        # Keep the existing diagnostic field name; its value is now the symmetry-aware angle.
        self.euler_xy_diff[supported] = errors[supported, 2]
        self.position_centered[supported] = errors[supported, 0] < position_tolerance
        self.z_distance_reached[supported] = errors[supported, 1] < success_threshold
        self.orientation_aligned[supported] = errors[supported, 2] < orientation_tolerance
        self.is_success[:] = self.position_centered & self.z_distance_reached & self.orientation_aligned
        if self.nut_seating_target is not None:
            if nut_position_tolerance <= 0 or nut_penetration_tolerance < 0:
                raise ValueError("Nut position tolerance must be positive; penetration tolerance nonnegative.")
            nuts = self.nut_mask[ids]
            geometry = self.nut_geometry[ids]
            target_pose = (
                self._root_offset.apply(self.fixed_asset)
                if self.nut_seating_target == "bolt_head"
                else self.variants.apply("assembled", self.fixed_asset)
            )
            position, quat = math_utils.subtract_frame_transforms(
                *target_pose, *self._root_offset.apply(self.held_asset)
            )
            position[:, 2] -= (
                geometry[:, 2] if self.nut_seating_target == "bolt_head" else geometry[:, 0] - geometry[:, 3]
            )
            errors = nut_seating_errors(position, math_utils.matrix_from_quat(quat), geometry[:, :2])
            self.xy_distance[nuts] = errors[nuts, 0]
            self.z_distance[nuts] = errors[nuts, 1]
            self.euler_xy_diff[nuts] = errors[nuts, 2]
            self.position_centered[nuts] = errors[nuts, 0] <= nut_position_tolerance
            self.z_distance_reached[nuts] = (errors[nuts, 1] >= -nut_penetration_tolerance) & (
                errors[nuts, 1] <= success_threshold
            )
            self.orientation_aligned[nuts] = errors[nuts, 2] <= orientation_tolerance
            self.is_success[nuts] = (self.position_centered & self.z_distance_reached & self.orientation_aligned)[nuts]
        return self.dummy_false_tensor
