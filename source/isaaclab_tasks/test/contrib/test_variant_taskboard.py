# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native board variant selection and reset-bank material regression."""

from isaaclab_newton.physics import NewtonCfg

from isaaclab.sim import SimulationCfg
from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(SimulationCfg(physics=NewtonCfg()))

from types import SimpleNamespace

import pytest
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.test.utils import DeviceScope, test_devices

from isaaclab_tasks.contrib.nist.factory_variant_scene_cfg import FactoryVariantSceneCfg
from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state, set_reset_state

pytestmark = [pytest.mark.integration, pytest.mark.kitless]


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_board_variant_and_bank_restore_keep_per_environment_contact_materials(device):
    scene_cfg = InteractiveSceneCfg(num_envs=2, env_spacing=2.0)
    scene_cfg.nistboard = FactoryVariantSceneCfg().nistboard.replace(
        spawn=sim_utils.MultiAssetSpawnerCfg(
            static=False,
            assets_cfg=[
                sim_utils.MeshCuboidCfg(
                    size=(width, 0.2, 0.03),
                    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                )
                for width in (0.2, 0.3)
            ],
        )
    )
    cfg = SimulationCfg(device=device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False)))
    with sim_utils.build_simulation_context(sim_cfg=cfg) as sim:
        sim._app_control_on_stop_handle = None
        scene = InteractiveScene(scene_cfg)
        sim.register_interactive_scene(scene)
        sim.reset()

        board = scene["nistboard"]
        model = sim.backend_manager.backend.model
        friction = wp.to_torch(board.root_view.get_attribute("shape_material_mu", model))
        restitution = wp.to_torch(board.root_view.get_attribute("shape_material_restitution", model))
        for row, (mu, bounce) in enumerate(((0.36, 0.05), (0.49, 0.1))):
            friction[row].fill_(mu)
            restitution[row].fill_(bounce)
        expected_friction, expected_restitution = friction.clone(), restitution.clone()

        rows = torch.arange(2, dtype=torch.int32, device=device)
        names = ("nistboard",)
        env = SimpleNamespace(scene=scene)
        bank = get_reset_state(env, rows, names)
        initial_ids = board.mesh_variant_ids.torch.clone()
        swapped_ids = 1 - initial_ids
        board.write_mesh_variant_to_sim(swapped_ids, rows)
        torch.testing.assert_close(board.mesh_variant_ids.torch, swapped_ids)
        torch.testing.assert_close(friction, expected_friction)
        torch.testing.assert_close(restitution, expected_restitution)

        set_reset_state(env, bank[1:], rows[1:], names)
        torch.testing.assert_close(board.mesh_variant_ids.torch, torch.stack((swapped_ids[0], initial_ids[1])))
        torch.testing.assert_close(friction, expected_friction)
        torch.testing.assert_close(restitution, expected_restitution)
