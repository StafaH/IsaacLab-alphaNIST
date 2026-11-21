# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Factory observations must consume authored state and recover a failed world."""

import pytest
import torch
import warp as wp

from isaaclab.app import launch_simulation
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import instantiate
from isaaclab.utils.math import quat_apply_inverse

from isaaclab_tasks.utils import resolve_task_config


@pytest.fixture(scope="module", params=test_devices(DeviceScope.DEFAULT_CUDA))
def factory_env(request):
    cfg, _ = resolve_task_config("IsaacContrib-Factory-State-Heteroscedastic-Franka", None, overrides=[])
    cfg.sim.device = request.param
    cfg.scene.num_envs = 32
    cfg.seed = 42
    reset = cfg.events.reset_strategies.params
    reset["state_table_size"] = 20
    choice = reset["reset_term"].params["terms"]["reset_strategies"].params["terms"]
    near_goal = choice["grasped_near_goal"]
    choice.clear()
    choice["grasped_near_goal"] = near_goal
    with launch_simulation(cfg):
        env = instantiate(cfg)
        try:
            env.reset()
            yield env
        finally:
            env.close()


def test_scene_cloud_refreshes_pose_after_authored_write(factory_env):
    env = factory_env
    env.reset()
    cloud = env.cfg.observations.perception.scene_point_cloud
    before = env.observation_manager.compute_group("perception").clone().reshape(env.num_envs, -1, 3)
    root_quat = env.scene["robot"].data.root_quat_w.torch[0:1].clone()
    asset = env.scene["held_asset"]
    pose = asset.data.root_link_pose_w.torch[0:1].clone()
    delta = torch.tensor([[0.01, 0.0, 0.0]], device=env.device)
    pose[:, :3] += delta
    asset.write_root_link_pose_to_sim(pose, env_ids=torch.tensor([0], device=env.device))
    # This group must work on its own, before another observation happens to run FK.
    after = env.observation_manager.compute_group("perception").clone().reshape(env.num_envs, -1, 3)
    start, count = cloud.params["fixed_num_points"], cloud.params["held_num_points"]
    actual = after[0, start : start + count] - before[0, start : start + count]
    expected = quat_apply_inverse(root_quat, delta).expand(count, -1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
    torch.testing.assert_close(after[1:], before[1:], atol=2e-6, rtol=0)


def test_solver_failure_returns_finite_autoreset_observations(factory_env, monkeypatch):
    env = factory_env
    env.reset()
    compute = env.termination_manager.compute

    def inject_then_compute():
        backend = env.sim.backend_manager.backend
        for name in ("robot", "held_asset"):
            env.scene[name].data.body_link_pose_w.torch[0].fill_(float("nan"))
            env.scene[name].data.body_com_vel_w.torch[0].fill_(float("nan"))
        wp.to_torch(backend.solver_ops.native.mjw_data.qpos)[0].fill_(float("nan"))
        wp.to_torch(backend.solver_ops.native.mjw_data.qvel)[0].fill_(float("nan"))
        backend.solver_ops.post_step(backend.state_0)
        return compute()

    monkeypatch.setattr(env.termination_manager, "compute", inject_then_compute)
    with torch.inference_mode():
        observations, rewards, terminated, _, _ = env.step(torch.zeros(env.num_envs, 8, device=env.device))
    assert terminated[0]
    assert rewards.isfinite().all()
    assert all(value.isfinite().all() for value in observations.values())
