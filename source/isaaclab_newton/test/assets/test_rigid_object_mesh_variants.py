# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Integration test for Newton rigid-object mesh variants."""

import pytest
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.sim.schemas import NewtonSDFCollisionCfg
from newton import Mesh

from pxr import Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.utils.configclass import configclass

from isaaclab_assets import ISAACLAB_ASSETS_DATA_DIR


def _mesh_asset(name: str, mass: float) -> sim_utils.UsdFileCfg:
    return sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_ASSETS_DATA_DIR}/Assets/Props/NIST/{name}.usd",
        mass_props=sim_utils.MassPropertiesCfg(mass=mass),
    )


@configclass
class _MeshVariantSceneCfg(InteractiveSceneCfg):
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[_mesh_asset("round_peg_4mm", 1.0), _mesh_asset("rectangular_peg_16mm", 8.0)]
        ),
        mesh_variants_enabled=True,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.2)),
    )


@configclass
class _MeshVariantCameraSceneCfg(_MeshVariantSceneCfg):
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        width=64,
        height=64,
        data_types=["depth"],
        renderer_cfg=NewtonWarpRendererCfg(),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.8), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
        spawn=sim_utils.PinholeCameraCfg(),
    )


@pytest.mark.isaacsim_ci
@pytest.mark.parametrize("root_body", [False, True])
def test_write_mesh_variant_updates_selected_environment(tmp_path, root_body: bool) -> None:
    """Switch collision geometry and inertia through the rigid-object API."""
    sim_cfg = SimulationCfg(
        device="cuda:0",
        gravity=(0.0, 0.0, 0.0),
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), use_cuda_graph=False),
    )
    with build_simulation_context(sim_cfg=sim_cfg, add_ground_plane=True) as sim:
        sim._app_control_on_stop_handle = None
        cfg = _MeshVariantSceneCfg(num_envs=2, env_spacing=2.0)
        for index, spawn in enumerate(cfg.object.spawn.assets_cfg):
            path = tmp_path / f"mesh_body_{index}.usda"
            stage = Usd.Stage.CreateNew(str(path))
            root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
            stage.SetDefaultPrim(root)
            body_path = "/Object" if root_body else f"/Object/Body_{index}"
            body = UsdGeom.Xform.Define(stage, body_path).GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(body)
            UsdPhysics.MassAPI.Apply(body)
            mesh = Mesh.create_box(*([0.01 * (index + 1)] * 3))
            shape = UsdGeom.Mesh.Define(stage, body_path + "/Collision")
            shape.GetPointsAttr().Set(mesh.vertices.tolist())
            shape.GetFaceVertexIndicesAttr().Set(mesh.indices.tolist())
            shape.GetFaceVertexCountsAttr().Set([3] * (len(mesh.indices) // 3))
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            stage.GetRootLayer().Save()
            spawn.usd_path = str(path)
            if index == 0:
                spawn.mesh_collision_props = {
                    body_path.removeprefix("/Object") + "/Collision": [NewtonSDFCollisionCfg(sdf_max_resolution=64)]
                }
        scene = InteractiveScene(cfg)
        sim.register_interactive_scene(scene)
        source = "/World/envs/env_0/Object" + ("" if root_body else "/Body_0") + "/Collision"
        assert sim.stage.GetPrimAtPath(source).GetAttribute("newton:sdfMaxResolution").Get() == 64
        sim.reset()

        asset = scene["object"]
        torch.testing.assert_close(asset.mesh_variant_ids.torch.cpu(), torch.tensor([0, 1], dtype=torch.int32))
        torch.testing.assert_close(asset.data.body_mass.torch[:, 0].cpu(), torch.tensor([1.0, 8.0]))

        asset.write_mesh_variant_to_sim(
            torch.tensor([1, 0], dtype=torch.int32, device=sim.device),
            torch.tensor([0, 1], dtype=torch.int32, device=sim.device),
        )
        wp.synchronize_device(sim.device)

        torch.testing.assert_close(asset.mesh_variant_ids.torch.cpu(), torch.tensor([1, 0], dtype=torch.int32))
        torch.testing.assert_close(asset.data.body_mass.torch[:, 0].cpu(), torch.tensor([8.0, 1.0]))


@pytest.mark.isaacsim_ci
def test_camera_depth_tracks_mesh_variant_switch() -> None:
    """The camera sees the selected collider in each world after a reset-time switch."""
    sim_cfg = SimulationCfg(
        device="cuda:0",
        gravity=(0.0, 0.0, 0.0),
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), use_cuda_graph=False),
    )
    with build_simulation_context(sim_cfg=sim_cfg, add_ground_plane=True) as sim:
        sim._app_control_on_stop_handle = None
        scene = InteractiveScene(_MeshVariantCameraSceneCfg(num_envs=2, env_spacing=2.0))
        sim.register_interactive_scene(scene)
        sim.reset()
        sim.step()
        scene.update(sim.get_physics_dt())

        camera = scene["camera"]
        before = camera.data.output["depth"].torch.clone()
        assert not torch.allclose(before[0], before[1])

        scene["object"].write_mesh_variant_to_sim(
            torch.tensor([1, 0], dtype=torch.int32, device=sim.device),
            torch.tensor([0, 1], dtype=torch.int32, device=sim.device),
        )
        sim.step()
        scene.update(sim.get_physics_dt())
        after = camera.data.output["depth"].torch
        torch.testing.assert_close(after, before.flip(0), atol=1e-4, rtol=0.0)
