# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Factory observations consume reset state without depending on another observation's forward pass."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.sim import SimulationCfg
from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(SimulationCfg(physics=NewtonCfg()))

from types import SimpleNamespace

import pytest
import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import build_simulation_context
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass

import isaaclab_tasks.contrib.nist.mdp.observations as observations

pytestmark = [pytest.mark.integration, pytest.mark.kitless]


def _object_cfg(name: str, x: float) -> RigidObjectCfg:
    cube = sim_utils.CuboidCfg(
        size=(0.1, 0.1, 0.1),
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
        mass_props=sim_utils.MassCfg(mass=1.0),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
    )
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.MultiAssetSpawnerCfg(assets_cfg=[cube, cube.copy()], static=False),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, 0.0, 1.0)),
    )


@configclass
class _ObservationSceneCfg(InteractiveSceneCfg):
    fixed_asset = _object_cfg("Fixed", 0.0)
    held_asset = _object_cfg("Held", 1.0)
    # One moving link is sufficient to exercise the robot-frame transform.
    robot = _object_cfg("Robot", 2.0)


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_observations_refresh_transforms_after_partial_reset(device: str, monkeypatch) -> None:
    """A reset clears terminal NaNs for its world while preserving the other world's observation."""
    sim_cfg = SimulationCfg(
        device=device,
        gravity=(0.0, 0.0, 0.0),
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False), use_cuda_graph=False),
    )
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_ObservationSceneCfg(num_envs=2, env_spacing=2.0))
        sim.register_interactive_scene(scene)
        sim.reset()
        env = SimpleNamespace(scene=scene, num_envs=2, device=device)

        # Fix sampled local geometry so only live Newton transforms determine the result.
        def sample_parts(env, asset, count):
            return torch.zeros((asset.num_mesh_variants, count, 3), device=device)

        def sample_robot(env, asset, cfg, count):
            return torch.zeros((count, 3), device=device), torch.zeros(count, dtype=torch.int32, device=device)

        monkeypatch.setattr(observations, "_sample_variant_points", sample_parts)
        monkeypatch.setattr(observations, "_sample_articulation_points", sample_robot)
        configs = (
            ObservationTermCfg(
                func=observations.scene_point_cloud_b,
                params={"fixed_num_points": 1, "held_num_points": 1, "robot_num_points": 1},
            ),
            ObservationTermCfg(
                func=observations.target_asset_pose_in_root_asset_frame,
                params={
                    "target_asset_cfg": SceneEntityCfg("held_asset"),
                    "root_asset_cfg": SceneEntityCfg("fixed_asset"),
                },
            ),
        )
        held = scene["held_asset"]
        env_ids = torch.tensor([0], dtype=torch.int32, device=device)
        for cfg, x_index in zip(configs, (3, 0), strict=True):
            observe = cfg.func(cfg, env)
            expected = observe(env, **cfg.params).clone()
            pose = held.data.root_link_pose_w.torch[[0]].clone()
            pose[:, 0] += 0.25
            expected[0, x_index] += 0.25
            # Emulate a solver's terminal body state. The reset writes finite authoritative joint state,
            # leaving body transforms dirty until the observation asks Newton to evaluate them.
            wp.to_torch(held.data.body_link_pose_w.warp)[0].fill_(torch.nan)
            held.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            torch.testing.assert_close(observe(env, **cfg.params), expected)
