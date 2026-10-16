# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Camera selection contracts that do not require a simulator."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "factory_camera_search", Path(__file__).parents[1] / "factory_camera_search.py"
)
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)


def test_pair_prefers_complementary_views():
    # Two high-scoring duplicate views miss the second frame. The third covers it.
    counts = np.array([[[16, 16], [0, 0]], [[16, 16], [0, 0]], [[0, 0], [16, 16]]])
    singles, pairs = search.rank_views(counts, np.zeros((2, 2)), np.array([0.5, 0.5]))
    np.testing.assert_allclose(singles, 0.5)
    assert pairs[0][0] == 1.0
    assert 2 in pairs[0][1:]
    assert pairs[-1] == (0.5, 0, 1)


def test_weights_balance_episodes_and_keep_matched_starts_together():
    labels = []
    for controller in ("teacher", "student"):
        for sample, steps in ((0, 1), (1, 3), (2, 5)):
            labels.extend(
                [dict(controller=controller, reset_strategy="pick", variant="rod", sample_index=sample)] * steps
            )
    selection = search.frame_weights(labels, False)
    validation = search.frame_weights(labels, True)
    assert not np.any(selection * validation)
    np.testing.assert_allclose([selection.sum(), validation.sum()], 1)
    for controller in ("teacher", "student"):
        for sample in (0, 2):
            indices = [
                i
                for i, label in enumerate(labels)
                if label["controller"] == controller and label["sample_index"] == sample
            ]
            np.testing.assert_allclose(selection[indices].sum(), 0.25)


def test_candidates_have_requested_distances_and_unique_positions():
    center = np.array([0.5, 0.0, 0.1])
    views = search.broad_views(center)
    assert len(views) == 96
    assert len({tuple(view["eye"]) for view in views}) == 96
    for view in views:
        np.testing.assert_allclose(np.linalg.norm(np.asarray(view["eye"]) - center), view["distance_m"])
    refined = search.refine_views(views, [0, 20], 64, 1)
    assert len(refined) == 64
    assert refined == search.refine_views(views, [0, 20], 64, 1)


def test_newton_variant_source_ids_and_invalid_depth():
    from types import SimpleNamespace

    import torch

    segmentation = torch.zeros((2, 128, 128, 1), dtype=torch.int32)
    depth = torch.ones((2, 128, 128, 1))
    segmentation[0, 0, 0, 0] = 10
    segmentation[0, 0, 1, 0] = 11
    segmentation[1, 0, 0, 0] = 12
    segmentation[1, 0, 1, 0] = 13
    depth[1, 0, 1, 0] = float("nan")
    camera = SimpleNamespace(
        cfg=SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="newton_warp")),
        data=SimpleNamespace(
            output={"instance_segmentation": segmentation, "depth": depth},
            info={
                "instance_segmentation": {
                    "idToLabels": {
                        10: "/World/envs/env_7/FixedAsset",
                        11: "/World/envs/env_7/HeldAsset",
                        12: "/World/envs/env_9/FixedAsset",
                        13: "/World/envs/env_9/HeldAsset",
                    }
                }
            },
        ),
    )
    np.testing.assert_array_equal(search.camera_pixel_counts(camera, 2), [[1, 1], [1, 0]])


def test_xz_mirror_reflects_forward_up_and_preserves_rotation():
    from scipy.spatial.transform import Rotation

    position = np.array([0.72157856, 0.50095852, 0.37205567])
    quaternion = np.array([0.27427253, 0.23769648, -0.79060024, 0.49317965])
    quaternion /= np.linalg.norm(quaternion)
    mirrored_position, mirrored_quaternion = search.mirror_camera_xz(position, quaternion)
    reflection = np.diag([1, -1, 1])
    rotation = Rotation.from_quat(quaternion).as_matrix()
    mirrored_rotation = Rotation.from_quat(mirrored_quaternion).as_matrix()
    np.testing.assert_allclose(mirrored_position, reflection @ position)
    np.testing.assert_allclose(mirrored_rotation, reflection @ rotation @ reflection)
    np.testing.assert_allclose(mirrored_rotation[:, 0], reflection @ rotation[:, 0])
    np.testing.assert_allclose(mirrored_rotation[:, 2], reflection @ rotation[:, 2])
    np.testing.assert_allclose(np.linalg.det(mirrored_rotation), 1)
    restored_position, restored_quaternion = search.mirror_camera_xz(mirrored_position, mirrored_quaternion)
    np.testing.assert_allclose(restored_position, position)
    np.testing.assert_allclose(restored_quaternion, quaternion)
