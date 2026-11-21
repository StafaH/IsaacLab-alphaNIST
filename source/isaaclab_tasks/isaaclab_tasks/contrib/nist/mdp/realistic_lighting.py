# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Dex realisticv2 near-table lighting distribution for AlphaNIST and OVRTX."""

from __future__ import annotations

import numpy as np

from pxr import Gf

from isaaclab.managers import ManagerTermBase
from isaaclab.sim import find_matching_prims

# Calibrated near_table sources from dextrah-unified's realisticv2 rig
# (0bea88751). The ceiling intensities include the per-row irradiance correction.
_CEILING_INTENSITY = (254454.72, 295058.55, 396692.89)


def _orientation(direction) -> Gf.Rotation:
    return Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*direction))


class RandomizeRealisticLabLights(ManagerTermBase):
    """Update analytic lighting for reset rows in OVRTX's detached native scene."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.rng = np.random.default_rng(np.random.SeedSequence([int(env.cfg.seed) % (2**32), 0x1AB11]))
        self.native = None
        self.camera = env.scene[cfg.params["camera_cfg"].name]
        prims_by_env = {
            str(prim.GetParent().GetPath()): prim
            for prim in find_matching_prims(env.scene[cfg.params["asset_cfg"].name].cfg.prim_path)
        }
        prims = [prims_by_env[path] for path in env.scene.env_prim_paths]
        self.roots = [str(prim.GetPath()) for prim in prims]
        self.closed = np.array([prim.GetChild("Sky").GetAttribute("inputs:intensity").Get() == 0 for prim in prims])
        self.env_ids = np.arange(env.num_envs)
        self.ceiling_paths = [[f"{root}/Ceiling{row}" for row in range(3)] for root in self.roots]
        self.sky_paths = [f"{root}/Sky" for root in self.roots]
        self.sun_paths = [f"{root}/Sun" for root in self.roots]

    def __call__(self, env, env_ids, asset_cfg, camera_cfg):
        if env_ids is None:
            ids = self.env_ids
        elif isinstance(env_ids, slice):
            ids = self.env_ids[env_ids]
        else:
            ids = env_ids.cpu().numpy()
        count = len(ids)
        if not count:
            return
        if self.native is None:
            self._bind_renderer(env.num_envs)
        closed = self.closed[ids]

        sliders = self.rng.uniform(0.08, 1.0, (count, 3))
        sliders[self.rng.random((count, 3)) < 0.15] = 0.0
        temperature = self.rng.uniform(3900.0, 4700.0, count)
        elevation = self.rng.uniform(12.0, 65.0, count)
        azimuth = self.rng.uniform(-50.0, 50.0, count)
        sunlight = (self.rng.random(count) >= 0.25) & ~closed
        sun = self.rng.uniform(1000.0, 6000.0, count) * sunlight
        sky = self.rng.uniform(300.0, 1100.0, count) * ~closed
        ceiling_paths = [path for env_id in ids for path in self.ceiling_paths[env_id]]
        sky_paths = [self.sky_paths[env_id] for env_id in ids]
        sun_paths = [self.sun_paths[env_id] for env_id in ids]
        self.native.write_attribute(
            ceiling_paths + sky_paths + sun_paths,
            "inputs:intensity",
            np.concatenate(((sliders * _CEILING_INTENSITY).ravel(), sky, sun)).astype(np.float32),
        )
        self.native.write_attribute(
            ceiling_paths + sun_paths,
            "inputs:colorTemperature",
            np.concatenate((np.repeat(temperature, 3), 3100.0 + 40.0 * elevation)).astype(np.float32),
        )

        elevation, azimuth = np.deg2rad(elevation), np.deg2rad(azimuth)
        directions = np.column_stack(
            (-np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation), -np.sin(elevation))
        )
        self.native.write_attribute(
            sun_paths,
            "omni:xform",
            np.stack([np.asarray(Gf.Matrix4d().SetRotate(_orientation(direction))) for direction in directions]),
            semantic=self.xform_semantic,
        )

    def _bind_renderer(self, num_envs):
        import ovrtx

        renderer = self.camera._renderer
        if renderer.cfg.renderer_type != "ovrtx" or renderer.backend.cfg.use_ovstage:
            raise ValueError("AlphaNIST realistic_v2 requires the detached OVRTX renderer.")
        native = renderer.backend.renderer
        products = sorted(renderer.backend.render_products)
        settings = list(native.query_prims(require_all=[(ovrtx.FilterKind.PRIM_TYPE, "RenderSettings")]))
        if not settings or not products:
            raise RuntimeError("Initialize the OVRTX camera before randomizing the lab lights.")
        native.write_attribute(self.sun_paths, "omni:resetXformStack", np.ones(num_envs, dtype=np.bool_))
        native.write_attribute(
            settings,
            "omni:rtx:scenePartitioning:showAllPartitionsByDefault",
            np.zeros(len(settings), dtype=np.bool_),
        )
        for name, value in (
            ("omni:rtx:pt:ris:meshLights", False),
            ("omni:rtx:rtpt:ris:meshLights", False),
            ("omni:rtx:rt:ambientLight:intensity", np.float32(0.0)),
        ):
            native.write_attribute(products, name, np.full(len(products), value))
        self.native = native
        self.xform_semantic = ovrtx.Semantic.XFORM_MAT4x4
