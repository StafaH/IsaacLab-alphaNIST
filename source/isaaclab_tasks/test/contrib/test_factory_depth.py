# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-channel depth preprocessing and visual-policy contracts."""

import pytest
import torch

from isaaclab_tasks.contrib.nist.mdp.depth import preprocess_factory_depth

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
