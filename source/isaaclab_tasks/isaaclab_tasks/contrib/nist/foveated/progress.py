# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetry-aware binary success for visual assembly policies."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_apply_inverse

from isaaclab_tasks.contrib.nist import assembly_keypoints as keypoints
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS
from isaaclab_tasks.contrib.nist.mdp.terminations import variant_progress_context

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

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv) -> None:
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
