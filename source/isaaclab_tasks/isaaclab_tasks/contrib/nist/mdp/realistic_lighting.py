# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Dex realisticv2 near-table lighting distribution for AlphaNIST and OVRTX."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from pxr import Gf, Sdf, UsdGeom, UsdLux

from isaaclab.managers import ManagerTermBase

_PANORAMAS = ("lab_reference", "lab_shades", "lab_adjacent", "lab_similar")
_CLOSED_SHADES = _PANORAMAS.index("lab_shades")
_LIGHT_ROOT = "/World/AlphaNistLabLighting"
_LAB_ASSETS = Path(__file__).resolve().parents[1] / "assets" / "realistic_lab"
# Calibrated near_table sources from dextrah-unified's realisticv2 rig
# (0bea88751). The ceiling intensities include the per-row irradiance correction.
_CEILING_Y = (0.5, -2.0, -4.5)
_CEILING_INTENSITY = (254454.72, 295058.55, 396692.89)
_SKY = (
    ((-0.014476, -0.967411, -0.252796), 61.74255),
    ((0.0, 0.0, -1.0), 0.0),
    ((-0.434199, -0.832195, -0.344852), 92.26190),
    ((-0.506568, -0.767048, -0.393733), 63.66171),
)


def _orientation(direction) -> Gf.Rotation:
    return Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*direction))


def _configure_floor(stage, ground, panorama_floor):
    """Style the existing floor or leave its appearance to the panorama."""
    if panorama_floor:
        # The collider is a sibling of the visual Environment subtree.
        stage.GetPrimAtPath(f"{ground}/Environment").SetActive(False)
        return
    floor_albedo = _LAB_ASSETS / "floor_albedo.png"
    if not floor_albedo.is_file():
        raise FileNotFoundError(f"Missing AlphaNIST lab floor texture: {floor_albedo}")
    shader = stage.GetPrimAtPath(f"{ground}/Looks/theGrid/Shader")
    shader.GetAttribute("inputs:diffuse_texture").Set(Sdf.AssetPath(str(floor_albedo)))
    # The default grid has one UV unit per two meters. The lab swatch covers 0.6 m.
    shader.GetAttribute("inputs:texture_scale").Set(Gf.Vec2f(2.0 / 0.6))
    shader.GetAttribute("inputs:reflection_roughness_texture_influence").Set(0.0)
    shader.GetAttribute("inputs:reflection_roughness_constant").Set(0.68)


def spawn_realistic_lab_lights(
    env, env_ids, panorama_dir: str | None, panorama_yaw_deg: float = 9.0, panorama_floor: bool = True
):
    """Author a panorama and the near-table analytic sources for each render partition."""
    if env.scene["eye"].cfg.renderer_cfg.renderer_type != "ovrtx":
        raise ValueError("AlphaNIST realistic_v2 requires OVRTX RGB rendering.")
    panorama_dir = panorama_dir or os.environ.get("ALPHANIST_LAB_PANORAMAS")
    if not panorama_dir:
        raise ValueError("Set ALPHANIST_LAB_PANORAMAS to dextrah/assets/lighting/realisticv1.")
    directory = Path(panorama_dir).expanduser().resolve()
    textures = [directory / f"{name}.png" for name in _PANORAMAS]
    if panorama_floor:
        textures[_PANORAMAS.index("lab_reference")] = _LAB_ASSETS / "lab_reference_floor.png"
    missing = [str(path) for path in textures if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing realisticv2 panoramas: {', '.join(missing)}")
    if not np.isfinite(panorama_yaw_deg):
        raise ValueError("The panorama yaw must be finite.")

    stage = env.sim.stage
    _configure_floor(stage, env.cfg.scene.ground.prim_path, panorama_floor)
    for env_id, origin in enumerate(env.scene.env_origins.cpu().numpy()):
        panorama = env_id % len(_PANORAMAS)
        root = f"{_LIGHT_ROOT}/env_{env_id}"
        UsdGeom.Xform.Define(stage, root)
        dome = UsdLux.DomeLight.Define(stage, f"{root}/Dome")
        dome.CreateTextureFileAttr(Sdf.AssetPath(str(textures[panorama])))
        dome.CreateTextureFormatAttr("latlong")
        dome.CreateIntensityAttr(1000.0)
        dome.CreateColorAttr((0.75, 0.75, 0.75))
        dome.CreateDiffuseAttr(0.1)
        dome.CreateSpecularAttr(0.1)
        UsdGeom.Xformable(dome).AddRotateZOp().Set(panorama_yaw_deg)
        lights = [dome]
        for row, y in enumerate(_CEILING_Y):
            ceiling = UsdLux.DiskLight.Define(stage, f"{root}/Ceiling{row}")
            ceiling.CreateRadiusAttr(0.18)
            ceiling.CreateNormalizeAttr(False)
            ceiling.CreateIntensityAttr(0.25 * _CEILING_INTENSITY[row])
            ceiling.CreateEnableColorTemperatureAttr(True)
            ceiling.CreateColorTemperatureAttr(4300.0)
            UsdGeom.Xformable(ceiling).AddTranslateOp().Set(Gf.Vec3d(*(origin + (0.0, y, 2.65))))
            lights.append(ceiling)
        sky = UsdLux.DistantLight.Define(stage, f"{root}/Sky")
        direction, angle = _SKY[panorama]
        sky.CreateAngleAttr(angle)
        sky.CreateIntensityAttr(0.0 if panorama == _CLOSED_SHADES else 700.0)
        sky.CreateEnableColorTemperatureAttr(True)
        sky.CreateColorTemperatureAttr(6500.0)
        sky.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        UsdGeom.Xformable(sky).AddOrientOp().Set(Gf.Quatf(_orientation(direction).GetQuat()))
        sun = UsdLux.DistantLight.Define(stage, f"{root}/Sun")
        sun.CreateAngleAttr(0.53)
        sun.CreateIntensityAttr(0.0)
        sun.CreateEnableColorTemperatureAttr(True)
        sun.CreateColorTemperatureAttr(4500.0)
        UsdGeom.Xformable(sun).AddOrientOp().Set(Gf.Quatf(1.0))
        for light in (*lights, sky, sun):
            light.GetPrim().CreateAttribute("omni:scenePartition", Sdf.ValueTypeNames.Token).Set(f"env_{env_id}")


class RandomizeRealisticLabLights(ManagerTermBase):
    """Update analytic lighting for reset rows in OVRTX's detached native scene."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.rng = np.random.default_rng(np.random.SeedSequence([int(env.cfg.seed) % (2**32), 0x1AB11]))
        self.native = None

    def __call__(self, env, env_ids):
        if env_ids is None:
            ids = np.arange(env.num_envs)
        elif isinstance(env_ids, slice):
            ids = np.arange(env.num_envs)[env_ids]
        else:
            ids = env_ids.cpu().numpy()
        count = len(ids)
        if not count:
            return
        if self.native is None:
            self._bind_renderer(env)
        roots = [f"{_LIGHT_ROOT}/env_{env_id}" for env_id in ids]
        closed = ids % len(_PANORAMAS) == _CLOSED_SHADES

        sliders = self.rng.uniform(0.08, 1.0, (count, 3))
        sliders[self.rng.random((count, 3)) < 0.15] = 0.0
        temperature = self.rng.uniform(3900.0, 4700.0, count)
        elevation = self.rng.uniform(12.0, 65.0, count)
        azimuth = self.rng.uniform(-50.0, 50.0, count)
        sunlight = (self.rng.random(count) >= 0.25) & ~closed
        sun = self.rng.uniform(1000.0, 6000.0, count) * sunlight
        sky = self.rng.uniform(300.0, 1100.0, count) * ~closed
        ceiling_paths = [f"{root}/Ceiling{row}" for root in roots for row in range(3)]
        sky_paths = [f"{root}/Sky" for root in roots]
        sun_paths = [f"{root}/Sun" for root in roots]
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

    def _bind_renderer(self, env):
        import ovrtx

        renderer = env.scene["eye"]._renderer
        if renderer.cfg.renderer_type != "ovrtx" or renderer.backend.cfg.use_ovstage:
            raise ValueError("AlphaNIST realistic_v2 requires the detached OVRTX renderer.")
        native = renderer.backend.renderer
        products = sorted(renderer.backend.render_products)
        settings = list(native.query_prims(require_all=[(ovrtx.FilterKind.PRIM_TYPE, "RenderSettings")]))
        if not settings or not products:
            raise RuntimeError("Initialize the OVRTX camera before randomizing the lab lights.")
        light_paths = [
            f"{_LIGHT_ROOT}/env_{env_id}/{name}"
            for env_id in range(env.num_envs)
            for name in ("Dome", "Ceiling0", "Ceiling1", "Ceiling2", "Sky", "Sun")
        ]
        native.write_attribute(
            light_paths,
            "omni:scenePartition",
            [f"env_{env_id}" for env_id in range(env.num_envs) for _ in range(6)],
            semantic=ovrtx.Semantic.TOKEN_STRING,
        )
        sun_paths = light_paths[5::6]
        native.write_attribute(sun_paths, "omni:resetXformStack", np.ones(env.num_envs, dtype=np.bool_))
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
