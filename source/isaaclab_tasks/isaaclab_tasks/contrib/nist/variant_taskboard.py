# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton taskboard whose installed fixtures change with the assembly."""

from collections.abc import Sequence

import torch
import warp as wp
from isaaclab_newton.assets.rigid_object.rigid_object import RigidObject


class VariantTaskboard(RigidObject):
    """Keep the board's per-environment contact materials across variant writes."""

    def write_mesh_variant_to_sim(
        self,
        variant_ids: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        if not self.is_initialized:
            super().write_mesh_variant_to_sim(variant_ids, env_ids)
            return
        rows = self._resolve_env_ids(env_ids)
        if isinstance(rows, wp.array):
            rows = wp.to_torch(rows)
        model = self._backend_manager.backend.model
        friction = wp.to_torch(self.root_view.get_attribute("shape_material_mu", model))[:, 0]
        restitution = wp.to_torch(self.root_view.get_attribute("shape_material_restitution", model))[:, 0]
        old_friction = friction[rows]
        old_restitution = restitution[rows]
        # Newton reloads authored shape properties on each swap, including the
        # swaps made by reset-bank restores. Keep this board's startup samples.
        super().write_mesh_variant_to_sim(variant_ids, rows)
        friction[rows] = old_friction
        restitution[rows] = old_restitution
