# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generate collision-screened random-start scenes for the camera tuner."""

import math

import numpy as np
import torch

from isaaclab.managers import EventTermCfg
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul

from isaaclab_tasks.contrib.nist.assembly_keypoints import NIST_BOARD_CFG
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import assembly_variant_context
from isaaclab_tasks.contrib.nist.utils.collision_analyzer_cfg import CollisionAnalyzerCfg
from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state, set_reset_state, temporary_seed

_AXES = ("x", "y", "z", "roll", "pitch", "yaw")
_RESET_EVENT = "reset_strategies"
_MAX_ATTEMPTS = 48


def _pose_range(values, label):
    low = np.r_[values["xyz_min_m"], values["rpy_min_deg"]]
    high = np.r_[values["xyz_max_m"], values["rpy_max_deg"]]
    bounds = np.stack((low, high), axis=-1)
    if not np.isfinite(bounds).all() or np.any(low > high):
        raise ValueError(f"{label} bounds must be finite, with each minimum at most its maximum.")
    bounds[3:] = np.deg2rad(bounds[3:])
    return dict(zip(_AXES, map(tuple, bounds.tolist()), strict=True))


def _format_bounds(pose_range):
    bounds = np.array([pose_range.get(axis, (0.0, 0.0)) for axis in _AXES])
    return {
        "xyz_min_m": bounds[:3, 0].tolist(),
        "xyz_max_m": bounds[:3, 1].tolist(),
        "rpy_min_deg": np.rad2deg(bounds[3:, 0]).tolist(),
        "rpy_max_deg": np.rad2deg(bounds[3:, 1]).tolist(),
    }


class InitialSceneSampler:
    """Reuse the task's prepared random-start terms and validity checks."""

    def __init__(self, env):
        self.env = env
        self.accumulator = env.event_manager.get_term_cfg(_RESET_EVENT)
        # The accumulator releases its generator config after filling the startup bank.
        self.generator = self.accumulator.params["reset_term"]
        terms = self.generator.params["terms"]
        self.partitions = terms[_RESET_EVENT].params["terms"]
        start = self.partitions["start_random"].params["terms"]
        self.default_ranges = {
            "board": {"xy_min_m": [-0.025, -0.025], "xy_max_m": [0.025, 0.025], "yaw_deg": [-10.0, 10.0]},
            "part": _format_bounds(start["reset_held_asset"].params["pose_range"]),
            "gripper": _format_bounds(start["reset_end_effector"].params["pose_range_b"]),
        }
        self.variants = assembly_variant_context(env)

    def reset(self, ranges, generation):
        """Generate a fresh batch or restore the prior batch if bounds yield too few valid starts."""
        part = _pose_range(ranges["part"], "Part")
        gripper = _pose_range(ranges["gripper"], "Gripper")
        board = ranges["board"]
        low = [*board["xy_min_m"], math.radians(board["yaw_deg"][0])]
        high = [*board["xy_max_m"], math.radians(board["yaw_deg"][1])]
        if not np.isfinite([low, high]).all() or np.any(np.asarray(low) > high):
            raise ValueError("Board bounds must be finite, with each minimum at most its maximum.")
        board_bounds = torch.tensor([low, high], device=self.env.device)

        terms = self.generator.params["terms"]
        start = self.partitions["start_random"].params["terms"]
        old_board, old_part, old_gripper = (
            terms["reset_fixed_asset"],
            start["reset_held_asset"],
            start["reset_end_effector"],
        )
        part_cfg = EventTermCfg(func=type(old_part.func), mode="reset", params={**old_part.params, "pose_range": part})
        gripper_cfg = EventTermCfg(
            func=type(old_gripper.func),
            mode="reset",
            params={
                **old_gripper.params,
                "pose_range_b": gripper,
                "ik_iterations": (28, 40),
                "pose_tolerance": (0.003, 0.10),
            },
        )
        for cfg in (part_cfg, gripper_cfg):
            cfg.func = cfg.func(cfg, self.env)

        def generate(env, env_ids):
            ids = torch.arange(env.num_envs, device=env.device)[env_ids]
            rejected = self._generate(ids)
            self.accepted_count = len(ids) - rejected

        terms["reset_fixed_asset"] = EventTermCfg(
            func=self._place_fixed_asset, mode="reset", params={"bounds": board_bounds}
        )
        start["reset_held_asset"] = part_cfg
        start["reset_end_effector"] = gripper_cfg
        manager = self.env.event_manager
        try:
            manager.set_term_cfg(_RESET_EVENT, EventTermCfg(func=generate, mode="reset"))
            with temporary_seed((self.env.cfg.seed + generation) % (2**32)):
                self.env.reset()
        finally:
            terms["reset_fixed_asset"] = old_board
            start["reset_held_asset"] = old_part
            start["reset_end_effector"] = old_gripper
            manager.set_term_cfg(_RESET_EVENT, self.accumulator)
        if self.accepted_count != self.env.num_envs:
            raise ValueError(
                f"Found {self.accepted_count} of {self.env.num_envs} valid starts. Widen or adjust the scene ranges."
            )

    def _generate(self, ids):
        env = self.env
        assets = self.accumulator.func.reset_assets
        previous = get_reset_state(env, ids, assets)
        pending = ids
        choice = self.generator.params["terms"][_RESET_EVENT].func
        choice.prepare(torch.zeros_like(choice.term_samples))
        try:
            for _ in range(_MAX_ATTEMPTS):
                self.variants.prepare(torch.randint(self.variants.num_variants, (env.num_envs,), device=env.device))
                self.generator.func(env, pending, **self.generator.params)
                valid = self.generator.func.is_valid[pending].clone()
                for condition in self.accumulator.func.acceptance_conditions.values():
                    params = {} if isinstance(condition, CollisionAnalyzerCfg) else condition.params
                    valid &= condition.func(env, pending, **params)
                pending = pending[~valid]
                if not len(pending):
                    break
        finally:
            if len(pending):
                set_reset_state(env, previous, ids, assets)
        return len(pending)

    def _place_fixed_asset(self, env, env_ids, bounds):
        """Rotate about the board center and keep the active fixture attached to it."""
        board = env.scene["nistboard"]
        default = board.data.default_root_state.torch[env_ids]
        nominal_rot = default[:, 3:7]
        position = default[:, :3] + env.scene.env_origins[env_ids]
        center_offset = position.new_tensor(NIST_BOARD_CFG.nist_board_center.pos).expand_as(position)
        offsets = torch.lerp(bounds[0], bounds[1], torch.rand((len(env_ids), 3), device=env.device))
        zero = torch.zeros_like(offsets[:, 2])
        rot = quat_mul(quat_from_euler_xyz(zero, zero, offsets[:, 2]), nominal_rot)
        position = position + quat_apply(nominal_rot, center_offset) - quat_apply(rot, center_offset)
        position[:, :2] += offsets[:, :2]
        fixed_pos, fixed_rot = self.variants.combine("board", position, rot, env_ids)
        self.variants.fixed_asset.write_root_pose_to_sim(torch.cat((fixed_pos, fixed_rot), dim=-1), env_ids=env_ids)
        self.variants.fixed_asset.write_root_velocity_to_sim(
            torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids
        )
