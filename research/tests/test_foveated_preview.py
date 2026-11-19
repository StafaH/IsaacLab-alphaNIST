# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import queue
from unittest.mock import Mock

import numpy as np
import torch
from alpha_nist_tools.foveated_preview import FoveatedPreview
from fovi.sensing.projection import CameraModel


def test_foveated_preview_maps_gaze_to_upright_native_pixels(tmp_path):
    height, width = 120, 160
    camera = CameraModel("pinhole", (height, width), (150.0, 151.5, 77.2, 61.3))
    rows, cols = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    frame = torch.stack((cols, rows, torch.full_like(cols, 200)), dim=-1).to(torch.uint8)
    gui = Mock()
    gui.add_text.return_value._impl.uuid = "gaze"
    preview = FoveatedPreview(gui, {"preview_foveated_resolution": 65}, queue.SimpleQueue())
    preview.set_camera_frame(frame, camera)
    preview.render(tmp_path)
    image = preview.image.image
    assert image.shape == (65, 65, 3)
    assert (image[0, 0] == 0).all()
    assert image[32, 50, 0] > image[32, 14, 0]
    assert image[50, 32, 1] > image[14, 32, 1]

    for u, v in [(0.73, 0.28), (1.0, 1.0), (0.0, 0.0)]:
        preview.update_setting("gaze", (u, v))
        preview.render(tmp_path)
        x = np.clip(u * width - 0.5, 0, width - 1)
        y = np.clip(v * height - 0.5, 0, height - 1)
        np.testing.assert_allclose(preview.image.image[32, 32], (x, y, 200), atol=1)
