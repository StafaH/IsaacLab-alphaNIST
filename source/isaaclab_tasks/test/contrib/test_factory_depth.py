# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-channel depth preprocessing and visual-policy contracts."""

import pytest
import torch
from tensordict import TensorDict

from isaaclab_tasks.contrib.nist.config.agents.depth_models import SpatialSoftmax2d
from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
from isaaclab_tasks.contrib.nist.mdp.depth import preprocess_factory_depth
from isaaclab_tasks.utils import resolve_task_config

pytestmark = pytest.mark.kitless


def test_depth_screening_preserves_one_channel_and_does_not_mutate_camera_image():
    depth = torch.tensor([float("nan"), float("inf"), -1.0, 0.0, 0.04, 0.05, 1.0, 2.0, 2.01]).reshape(1, 1, 9, 1)
    original = depth.clone()
    image = preprocess_factory_depth(depth)
    torch.testing.assert_close(image, torch.tensor([0, 0, 0, 0, 0, 0.025, 0.5, 1, 0]).reshape(1, 1, 9, 1))
    torch.testing.assert_close(depth, original, equal_nan=True)


@pytest.mark.parametrize("near,far", [(0.0, 2.0), (2.0, 1.0), (0.05, float("inf"))])
def test_depth_rejects_invalid_limits(near, far):
    with pytest.raises(ValueError, match="Depth limits"):
        preprocess_factory_depth(torch.ones(1, 2, 2, 1), near=near, far=far)


def test_spatial_softmax_preserves_image_coordinate_convention():
    features = torch.full((1, 2, 3, 5), -100.0)
    features[0, 0, 0, -1] = 100.0
    features[0, 1, -1, 0] = 100.0
    coordinates = SpatialSoftmax2d(2, 3, 5)(features)
    torch.testing.assert_close(coordinates, torch.tensor([[1.0, -1.0, -1.0, 1.0]]))


def test_registered_depth_actor_uses_both_views_without_privileged_inputs():
    _, runner = resolve_task_config("IsaacContrib-Factory-Variant-Depth-Franka", "rsl_rl_cfg_entry_point", overrides=[])
    observations = TensorDict(
        {
            "proprio": torch.randn(2, 85),
            "wrist_depth_1": torch.rand(2, 128, 128, 1),
            "wrist_depth_2": torch.rand(2, 128, 128, 1),
        },
        batch_size=[2],
    ).requires_grad_()
    cfg = runner.actor.to_dict()
    cfg.pop("class_name")
    actor = SimBaModel(observations, runner.obs_groups, "actor", 8, **cfg)
    actions = actor(observations)
    assert actions.shape == (2, 8)
    assert torch.isfinite(actions).all()
    actions.square().sum().backward()
    for name in ("wrist_depth_1", "wrist_depth_2"):
        assert observations[name].grad.abs().sum() > 0
    assert "policy" not in observations and "perception" not in observations
