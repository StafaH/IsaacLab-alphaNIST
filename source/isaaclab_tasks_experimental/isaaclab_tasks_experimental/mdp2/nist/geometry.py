# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The geometry of the assembly variants, as tables with one row per variant.

It is the geometry that :class:`~isaaclab_tasks.contrib.nist.mdp.AssemblyVariantContext` keeps for MDP1, built without
an environment. Warp terms read :attr:`VariantGeometry.table`, whose rows pack each variant's insertion geometry into
floats at the offsets of :data:`ROW`; the reset-state generator reads the Torch tensors.
"""

from __future__ import annotations

import functools

import torch
import warp as wp

import isaaclab.utils.math as math_utils

from isaaclab_tasks.contrib.nist.assembly_profile import AssemblyProfile
from isaaclab_tasks.contrib.nist.assembly_profile_cfg import DiscreteYawCfg
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import insertion_axis_and_mode

AXES = ("x", "y", "z", "roll", "pitch", "yaw")
OFFSET_NAMES = ("board", "fixed_tip", "held_align", "held_grasp_point", "held_grasp_middle", "assembled")
NUM_VARIANTS = len(ASSEMBLY_VARIANTS)
MAX_CANDIDATES = max(len(variant.insertion_keypoint.offsets_group()) for variant in ASSEMBLY_VARIANTS)


class ROW:
    """Offsets of the values in a row of :attr:`VariantGeometry.table`."""

    ASSEMBLED = 0  # Assembled pose of the held asset's insertion frame in the fixed asset's frame (7)
    ASSEMBLED_IN_TIP = 7  # The same pose in the fixed asset's tip frame (7)
    AXIS = 14  # Symmetry axis of the insertion frame (3)
    MODE = 17  # 0 a fixed frame, 1 discrete equivalents, 2 a continuous axial equivalence
    FRAME_RADIUS = 18  # Radius [m] that weighs rotation against position when choosing an observed frame
    SUCCESS_AXES = 19  # 1 for each of x, y, z, roll, pitch, yaw that success checks, else 0 (6)
    SEATING_PLANE = 25  # Height [m] of the seating face above the insertion frame, 0 without one
    LATERAL_LIMIT = 26  # Largest lateral error [m] of a success
    MINIMUM_DEPTH = 27  # Least depth error [m] of a success, -inf without a seating face
    COUNT = 28  # Number of equivalent insertion frames
    CANDIDATES = 29  # The equivalent insertion frames (7 each)
    WIDTH = 29 + 7 * MAX_CANDIDATES


@functools.cache
def variant_geometry(device: str) -> VariantGeometry:
    """Return the geometry of the assembly variants on ``device``, built once."""
    return VariantGeometry(device)


class VariantGeometry:
    """Offsets, insertion frames, grasp frames, reset ranges, and profiles of every assembly variant."""

    def __init__(self, device: str):
        self.device = device
        self.names = ASSEMBLY_VARIANT_NAMES
        offsets = torch.tensor(
            [
                [
                    variant.board_offset.pose,
                    variant.fixed_tip.pose,
                    variant.held_align.pose,
                    variant.held_grasp_point.pose,
                    variant.held_grasp_middle.pose,
                    AssemblyProfile(variant.profile).assembled_offset.pose,
                ]
                for variant in ASSEMBLY_VARIANTS
            ],
            device=device,
        )
        self.offsets = {name: offsets[:, i] for i, name in enumerate(OFFSET_NAMES)}
        """Pose ``(V, 7)`` of each named keypoint in its asset's root frame."""
        self.ranges = {
            name: torch.tensor(
                [[getattr(variant, attribute)[axis] for axis in AXES] for variant in ASSEMBLY_VARIANTS], device=device
            )
            for name, attribute in (
                ("grasped", "grasped_pose_range"),
                ("grasped_centered", "grasped_pose_range_centered"),
            )
        }
        """Pose ranges ``(V, 6, 2)`` of the gripper about the fixed tip when the held asset is in the gripper."""
        self.grasp_diameters = torch.tensor([v.held_grasp_diameter for v in ASSEMBLY_VARIANTS], device=device)
        # Discrete yaw starts are symmetries that the insertion frames cover, so the profiles leave them out.
        self.profiles = tuple(
            AssemblyProfile(
                variant.profile.replace(
                    segments=[
                        segment.replace(start_sampler=None)
                        if isinstance(segment.start_sampler, DiscreteYawCfg)
                        else segment
                        for segment in variant.profile.segments
                    ]
                )
            )
            for variant in ASSEMBLY_VARIANTS
        )
        self.keypoints = self._equivalent_keypoints()
        """Each variant's equivalent ``(V, K, 7)`` poses and counts ``(V,)`` of the held keypoints."""
        self.table = wp.from_torch(self._table())
        """The rows of :data:`ROW`, ``(V, ROW.WIDTH)``."""

    def _equivalent_keypoints(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Derive each held keypoint from every equivalent insertion frame, never only the first one."""
        keypoints = {name: [] for name in ("held_align", "held_grasp_point", "held_grasp_middle")}
        for variant in ASSEMBLY_VARIANTS:
            poses = variant.insertion_keypoint.offsets_group()
            reference = variant.held_align
            if variant.seating_face_height is not None:
                reference = reference.replace(pos=(*reference.pos[:2], variant.seating_face_height))
            # Each candidate defines a rigid transform C_i * inverse(reference).
            transforms = reference.subtract(poses[:, :3], poses[:, 3:])
            for name, group in keypoints.items():
                pos, quat = getattr(variant, name).combine(*transforms)
                group.append(torch.cat((pos, quat), dim=-1))
        tables = {}
        for name, groups in keypoints.items():
            width = max(len(group) for group in groups)
            poses = torch.stack([torch.cat((group, group[:1].expand(width - len(group), -1))) for group in groups])
            counts = torch.tensor([len(group) for group in groups])
            tables[name] = poses.to(self.device), counts.to(self.device)
        return tables

    def _table(self) -> torch.Tensor:
        table = torch.zeros(NUM_VARIANTS, ROW.WIDTH)
        assembled = self.offsets["assembled"].cpu()
        tip = self.offsets["fixed_tip"].cpu()
        tip_pos, tip_quat = math_utils.subtract_frame_transforms(
            tip[:, :3], tip[:, 3:], assembled[:, :3], assembled[:, 3:]
        )
        for v, variant in enumerate(ASSEMBLY_VARIANTS):
            candidates = variant.insertion_keypoint.offsets_group()
            axis, mode = insertion_axis_and_mode(variant.insertion_keypoint, len(candidates))
            seated = variant.seating_face_height is not None
            row = table[v]
            row[ROW.ASSEMBLED : ROW.ASSEMBLED + 7] = assembled[v]
            row[ROW.ASSEMBLED_IN_TIP : ROW.ASSEMBLED_IN_TIP + 7] = torch.cat((tip_pos[v], tip_quat[v]))
            row[ROW.AXIS : ROW.AXIS + 3] = torch.tensor(axis)
            row[ROW.MODE] = mode
            row[ROW.FRAME_RADIUS] = variant.insertion_keypoint.frame_radius
            row[ROW.SUCCESS_AXES : ROW.SUCCESS_AXES + 6] = torch.tensor(
                [float(a in variant.success_axes) for a in AXES]
            )
            row[ROW.SEATING_PLANE] = variant.seating_face_height - variant.held_align.pos[2] if seated else 0.0
            row[ROW.LATERAL_LIMIT] = 0.0005 if seated else 0.0025
            row[ROW.MINIMUM_DEPTH] = -0.0005 if seated else -float("inf")
            row[ROW.COUNT] = len(candidates)
            # Pad with the first frame, as MDP1 does, so that every row holds MAX_CANDIDATES frames.
            padded = torch.cat((candidates, candidates[:1].expand(MAX_CANDIDATES - len(candidates), -1)))
            row[ROW.CANDIDATES :] = padded.flatten()
        return table.to(self.device).contiguous()

    def offset(self, name: str, variants: torch.Tensor) -> torch.Tensor:
        """Return the ``name`` keypoint poses ``(N, 7)`` of ``variants``."""
        return self.offsets[name][variants]
