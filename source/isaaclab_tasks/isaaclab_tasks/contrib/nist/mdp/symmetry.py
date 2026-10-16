# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in symmetry-aware relative pose observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ObservationTermCfg, SceneEntityCfg

from ..assembly_variants import ASSEMBLY_VARIANT_NAMES
from ..symmetry import factory_symmetry, symmetry_pose_candidates, symmetry_rotations
from ..utils.pose_offset import Offset
from .observations import target_asset_pose_in_root_asset_frame

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class symmetry_relative_pose(target_asset_pose_in_root_asset_frame):
    """Centered pose candidates with 6D rotations, using live mesh-variant indices."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv) -> None:
        if "target_asset_offset" in cfg.params:
            raise ValueError("symmetry_relative_pose uses authored held frames; do not supply target_asset_offset.")
        super().__init__(cfg, env)
        specs = [factory_symmetry(name, cfg.params.get("rod_axial_samples", 8)) for name in ASSEMBLY_VARIANT_NAMES]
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
