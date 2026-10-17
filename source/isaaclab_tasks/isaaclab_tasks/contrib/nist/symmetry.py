# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Finite held-object symmetries for the experimental Factory teacher.

Transforms act about the object center, in authored object coordinates. Unknown
assets retain the identity symmetry and authored origin; they are never flipped.
"""

import math
from dataclasses import dataclass

import torch


def nut_seating_errors(position: torch.Tensor, rotation: torch.Tensor, face_heights: torch.Tensor) -> torch.Tensor:
    """Measure nut seating without selecting an authored face or yaw.

    Args:
        position: Nut root in the bolt seating frame [m], shape (N, 3).
        rotation: Nut rotation in the bolt seating frame, shape (N, 3, 3).
        face_heights: Local lower/upper face-center heights [m], shape (N, 2).

    Returns:
        Lateral face-center distance [m], signed axial seating gap [m], and
        unsigned axis tilt [rad], shape (N, 3). Negative gap means overtravel.
        This measures face centers, not mesh intersection or thread engagement.
    """
    axis = rotation[..., :, 2]
    height = torch.where(axis[:, 2] >= 0, face_heights[:, 0], face_heights[:, 1])
    face = position + height[:, None] * axis
    tilt = torch.acos(axis[:, 2].abs().clamp(max=1.0))
    return torch.stack((face[:, :2].norm(dim=-1), face[:, 2], tilt), dim=-1)


@dataclass(frozen=True)
class FactorySymmetry:
    """Held-object symmetry metadata; center is in local coordinates [m]."""

    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axial_order: int = 1
    reversible: bool = False
    insertion_success: bool = False
    """Whether the rod/peg insertion error contract has been validated for this asset."""
    flip_yaw: float = 0.0
    """Axial rotation composed with the transverse flip [rad]."""


def factory_symmetry(
    name: str, rod_axial_samples: int = 8, *, gear_symmetry: bool = False, nut_symmetry: str | None = None
) -> FactorySymmetry:
    """Get nominal NIST symmetries; rods approximate continuous axial symmetry.

    Args:
        name: Assembly variant name.
        rod_axial_samples: Number of rotations used to discretize a rod's axial symmetry.
        gear_symmetry: Include NIST gear tooth-period rotations in observations.
        nut_symmetry: None preserves existing inputs; ``identity`` centers nut
            inputs, while ``flip`` additionally pools over an approximate face flip.
    """
    if not isinstance(rod_axial_samples, int) or rod_axial_samples < 1:
        raise ValueError("rod_axial_samples must be positive.")
    if nut_symmetry not in (None, "identity", "flip"):
        raise ValueError("nut_symmetry must be None, 'identity', or 'flip'.")
    nuts = {
        "nut_thread_m4": (0.0064135, 120.0),
        "nut_thread_m8": (0.012590, 300.0),
        "nut_thread_m12": (0.0179995, 120.0),
        "nut_thread_m16": (0.019156, 60.0),
    }
    if nut_symmetry is not None and name in nuts:
        center_z, angle = nuts[name]
        return FactorySymmetry(
            center=(0.0, 0.0, center_z), reversible=nut_symmetry == "flip", flip_yaw=math.radians(angle)
        )
    if name in {f"rod_insert_{size}mm" for size in (4, 8, 12, 16)}:
        return FactorySymmetry((0.0, 0.0, 0.025), rod_axial_samples, reversible=True, insertion_success=True)
    if name in {f"peg_insert_{size}mm" for size in (4, 8, 12, 16)}:
        return FactorySymmetry(
            (0.0, 0.0, 0.025), 4 if name == "peg_insert_4mm" else 2, reversible=True, insertion_success=True
        )
    if gear_symmetry:
        gears = {
            "gear_mesh_small": (0.05075, 20),
            "gear_mesh_medium": (0.02025, 40),
            "gear_mesh_large": (-0.03025, 60),
        }
        if name in gears:
            shaft_x, order = gears[name]
            # The variant scene tests shaft seating without neighboring gears.
            # Preserve its yaw-independent success contract, and never flip hubs.
            return FactorySymmetry((shaft_x, 0.0, 0.0175), order)
    return FactorySymmetry()


def symmetry_rotations(spec: FactorySymmetry, device: str | torch.device = "cpu") -> torch.Tensor:
    """Return proper local rotations, shape (G, 3, 3), including identity first."""
    if not isinstance(spec.axial_order, int) or spec.axial_order < 1:
        raise ValueError("axial_order must be positive.")
    angle = torch.arange(spec.axial_order, device=device) * (2.0 * math.pi / spec.axial_order)
    c, s = angle.cos(), angle.sin()
    rotations = torch.eye(3, device=device).repeat(spec.axial_order, 1, 1)
    rotations[:, 0, 0] = c
    rotations[:, 0, 1] = -s
    rotations[:, 1, 0] = s
    rotations[:, 1, 1] = c
    if spec.reversible:
        c, s = math.cos(spec.flip_yaw), math.sin(spec.flip_yaw)
        flip = rotations.new_tensor([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])
        rotations = torch.cat((rotations, rotations @ flip))
    return rotations


def symmetry_complete_points(points: torch.Tensor, spec: FactorySymmetry) -> torch.Tensor:
    """Complete seed orbits at a fixed point budget; input/output shape (N, 3), in [m].

    Uses N/G input seeds. The caller must not truncate or individually subsample
    the returned orbits. Exact invariance is only promised for the finite group.
    """
    rotations = symmetry_rotations(spec, points.device).to(points.dtype)
    count = len(rotations)
    if len(points) % count:
        raise ValueError(f"Point budget {len(points)} must be divisible by symmetry order {count}.")
    center = points.new_tensor(spec.center)
    seeds = points[: len(points) // count] - center
    return (torch.einsum("gij,nj->gni", rotations, seeds) + center).reshape_as(points)


def symmetry_complete_points_masked(points: torch.Tensor, spec: FactorySymmetry) -> tuple[torch.Tensor, torch.Tensor]:
    """Return complete point orbits [m] and a validity mask within an N-point budget.

    Output shapes are (N, 3) and (N,). Unused slots are zero padded. At least one
    full orbit must fit. Padding must be excluded from downstream pooling.

    Args:
        points: Seed candidates in authored object coordinates [m], shape (N, 3).
        spec: Local center and finite symmetry group.

    Returns:
        Padded orbit coordinates [m] and their boolean validity mask.
    """
    order = len(symmetry_rotations(spec, points.device))
    valid_count = len(points) // order * order
    if valid_count == 0:
        raise ValueError(f"Point budget must fit at least one {order}-point symmetry orbit.")
    output = torch.zeros_like(points)
    output[:valid_count] = symmetry_complete_points(points[:valid_count], spec)
    mask = torch.arange(len(points), device=points.device) < valid_count
    return output, mask


def symmetry_pose_candidates(
    position: torch.Tensor,
    rotation: torch.Tensor,
    centers: torch.Tensor,
    symmetries: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Encode center displacement [m], two rotation columns, and validity, shape (N, G, 10).

    Position and rotation express the authored held frame in the fixed target
    frame. Centers and right-acting symmetries are in held-object coordinates.
    Padding has identity rotations and mask zero; downstream pooling must mask it.
    """
    center = position + (rotation @ centers.unsqueeze(-1)).squeeze(-1)
    candidates = rotation[:, None] @ symmetries
    six_d = candidates[..., :2].transpose(-1, -2).reshape(*candidates.shape[:-2], 6)
    return torch.cat((center[:, None].expand(-1, candidates.shape[1], -1), six_d, mask[..., None]), -1)


def symmetry_insertion_errors(
    position: torch.Tensor,
    rotation: torch.Tensor,
    centers: torch.Tensor,
    symmetries: torch.Tensor,
    mask: torch.Tensor,
    continuous_axial: torch.Tensor,
    position_tolerance: float = 0.0025,
    orientation_tolerance: float = 0.025,
    success_threshold: float = 0.001,
) -> torch.Tensor:
    """Return lateral [m], axial [m], angular [rad] errors of one equivalent pose.

    Inputs express the held authored frame in the assembled target frame, with
    per-object local centers and padded symmetry groups. Continuous axial objects
    ignore yaw. A successful candidate takes precedence; otherwise select the
    smallest maximum normalized error. All three errors come from the same pose.
    Axial acceptance retains the legacy upper threshold, with no lower bound.
    """
    if min(position_tolerance, orientation_tolerance, success_threshold) <= 0:
        raise ValueError("Insertion tolerances must be positive.")
    candidate_rotations = rotation[:, None] @ symmetries
    center = position + (rotation @ centers[..., None]).squeeze(-1)
    tips = center[:, None] - (candidate_rotations @ centers[:, None, :, None]).squeeze(-1)
    xy = tips[..., :2].norm(dim=-1)
    z = tips[..., 2]
    tilt = candidate_rotations[..., 2, 2].clamp(-1, 1).acos()
    angle = ((candidate_rotations.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1).acos()
    angle = torch.where(continuous_axial[:, None], tilt, angle)
    depth_error = z.clamp_min(0) / success_threshold
    score = torch.stack((xy / position_tolerance, depth_error, angle / orientation_tolerance), -1).amax(-1)
    score = score.masked_fill(~mask.bool(), float("inf"))
    selected = score.argmin(-1)
    errors = torch.stack((xy, z, angle), -1)
    return errors[torch.arange(len(position), device=position.device), selected]
