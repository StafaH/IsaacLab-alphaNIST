# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native body-variant rendering without task or perception dependencies."""

import numpy as np
import pytest
import warp as wp

pytestmark = pytest.mark.kitless


def test_visual_variant_switch_preserves_body_pose_and_hides_inactive_geometry():
    """The supported camera renders selected variants into stable caller buffers."""
    import newton
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_newton.renderers.newton_variant_warp_renderer import _SensorCameraAdapter

    variants = []
    for color in ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
        variant = newton.ModelBuilder()
        body = variant.add_body()
        variant.add_shape_sphere(body, radius=0.5, color=color)
        variants.append(variant)
    prototype = newton.ModelBuilder()
    body = prototype.add_body(xform=wp.transform((0.0, 0.0, -2.0), wp.quat_identity()))
    prototype.add_body_variants(body, variants)
    builder = newton.ModelBuilder()
    builder.replicate(prototype, 2)
    model = builder.finalize(device="cpu")
    state = model.state()
    original_pose = state.body_q.numpy().copy()
    camera = _SensorCameraAdapter(model, NewtonWarpRendererCfg())
    rays = newton.sensors.SensorCamera.compute_camera_rays_pinhole(8, 8, camera_fov=0.6, device="cpu").reshape(
        (1, 8, 8, 2)
    )
    transforms = wp.array([[wp.transform_identity(), wp.transform_identity()]], dtype=wp.transformf, device="cpu")
    image = wp.zeros((2, 1, 8, 8), dtype=wp.uint32, device="cpu")
    pointer = image.ptr
    for choices in ([0, 1], [1, 1]):
        model.select_body_variants(wp.array(choices, dtype=wp.int32, device="cpu"))
        model.bvh_refit_shapes(state)
        camera.update(state, transforms, rays, color_image=image)
        rgb = image.numpy().view(np.uint8).reshape(2, 8, 8, 4)
        for env, variant in enumerate(choices):
            expected_channel = 0 if variant == 0 else 2
            other_channel = 2 if variant == 0 else 0
            assert rgb[env, 4, 4, expected_channel] > rgb[env, 4, 4, other_channel]
        assert image.ptr == pointer
        np.testing.assert_array_equal(state.body_q.numpy(), original_pose)
