# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Portable replay preserves executed camera geometry and episode boundaries."""

import base64
import gzip
import json
import struct
from types import SimpleNamespace

import newton
import numpy as np
import pytest
import torch
import warp as wp
from alpha_nist_tools.browser_replay import BrowserRecorder, pack_arrays


def _read_packet(path):
    raw = gzip.decompress(base64.b64decode(path.read_text().split(" = '")[-1].split("'")[0]))
    size = struct.unpack("<I", raw[:4])[0]
    header = json.loads(raw[4 : 4 + size])
    arrays = {
        name: np.frombuffer(
            raw, dtype=entry["dtype"], count=int(np.prod(entry["shape"])), offset=4 + size + entry["offset"]
        ).reshape(entry["shape"])
        for name, entry in header["arrays"].items()
    }
    return header, arrays


@pytest.mark.parametrize("uniform", [False, True])
def test_replay_preserves_local_poses_camera_warp_mask_and_terminal_frame(tmp_path, uniform):
    builder = newton.ModelBuilder()
    for x in (0, 10):
        builder.begin_world()
        body = builder.add_body(xform=wp.transformf(x, 0, 0, 0, 0, 0, 1), is_kinematic=True)
        builder.add_shape_box(body, hx=0.1, hy=0.2, hz=0.3)
        builder.end_world()
    builder.add_ground_plane()
    model = builder.finalize(device="cpu")
    state = model.state()
    rays = np.zeros((1, 2, 2, 2, 3), dtype=np.float32)
    rays.reshape(4, 2, 3)[:, 1] = [[0, 0, -1], [0.6, 0, -0.8], [0, 0.6, -0.8], [-0.6, 0, -0.8]]
    cameras = np.array([[[0.9, 0, 0.3, 0, 0, 0, 1], [10.9, 0, 0.3, 0, 0.6, 0, 0.8]]], dtype=np.float32)
    order = torch.tensor([2, 0, 3, 1])
    mask = torch.tensor([[True, False, True, True], [False, True, True, False]])
    updates = []
    eye = SimpleNamespace(
        _pooler=None,
        _native_grid=True,
        _grid_indices=order,
        _renderer=SimpleNamespace(backend=SimpleNamespace(model=model, state_0=state)),
        _render_data=SimpleNamespace(
            camera_rays=SimpleNamespace(numpy=lambda: rays), camera_transforms=SimpleNamespace(numpy=lambda: cameras)
        ),
        cfg=SimpleNamespace(foveated_res=2, to_dict=lambda: {}),
        _sampling_coords=SimpleNamespace(valid_mask=torch.tensor([True, True, True, False])),
        calibrated_fov_sample_mask=lambda: mask,
        data=SimpleNamespace(output={"rgb": torch.ones((2, 2, 2, 3), dtype=torch.uint8)}),
        update=lambda *a, **kw: updates.append(kw),
    )

    class Scene(dict):
        env_origins = torch.tensor([[0, 0, 0], [10, 0, 0]])

    env = SimpleNamespace(scene=Scene(eye=eye), step_dt=0.04)
    cases = [{"id": f"case-{i}", "variant": "box", "reset": "initial"} for i in range(2)]
    cases[1]["trial"] = 1  # Legacy captures omit trial; repeated task/reset starts must remain distinct.
    if uniform:
        eye.cfg = SimpleNamespace(width=2, height=2, to_dict=lambda: {})
        eye._invalid_pixels = torch.tensor([[[[False], [True]], [[False], [False]]]])
        wrist_cameras = cameras.copy()
        wrist_cameras[..., 2] += 0.5
        env.scene["wrist_eye"] = SimpleNamespace(
            **{
                **vars(eye),
                "_render_data": SimpleNamespace(
                    camera_rays=SimpleNamespace(numpy=lambda: rays),
                    camera_transforms=SimpleNamespace(numpy=lambda: wrist_cameras),
                ),
            }
        )
    recorder = BrowserRecorder(env, cases, tmp_path, 42, camera_names=("eye", "wrist_eye") if uniform else ("eye",))
    recorder.capture([0, 1])
    recorder.step = 1
    terminal = state.body_q.numpy()
    terminal[1, 1] = 0.125
    state.body_q.assign(terminal)
    recorder.capture([0, 1], terminal=True)
    recorder.capture([0, 1], terminal=True)  # horizon flush replaces the same timestamp
    if uniform:
        wrist_cameras[0, 1, 2] += 0.1
        recorder.capture([0, 1])
    cameras[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid replay poses"):
        recorder.capture([1])
    cameras[0, 1, 0] = 10.9
    event = {"step": 1, "reasons": ["success", "abnormal"], "success": True}
    cases[1]["first_training_termination"] = event
    cases[1]["scores"] = {"training_success": True}
    recorder.close()
    header, _ = _read_packet(tmp_path / "browser/episodes/case-1.js")
    assert header["metadata"]["first_training_termination"] == event
    scene_header, scene_arrays = _read_packet(tmp_path / "browser/scene.js")
    global_shape = next(shape for shape in scene_header["metadata"]["cases"][1]["shapes"] if shape["body"] == -1)
    np.testing.assert_allclose(global_shape["pose"][:3], [-10, 0, 0])
    _, episode = _read_packet(tmp_path / "browser/episodes/case-1.js")
    np.testing.assert_array_equal(
        scene_arrays["directions"], rays.reshape(4, 2, 3)[np.arange(4) if uniform else order, 1]
    )
    np.testing.assert_allclose(episode["camera"][:, :3], [[0.9, 0, 0.3]] * 2, atol=1e-6)
    np.testing.assert_allclose(episode["camera"][:, 3:], [[0, 0.6, 0, 0.8]] * 2)
    np.testing.assert_allclose(episode["bodies"][:, 0, :3], [[0, 0, 0], [0, 0.125, 0]])
    np.testing.assert_array_equal(episode["steps"], [0, 1])
    np.testing.assert_array_equal(
        np.unpackbits(episode["mask"], axis=-1, bitorder="little")[:, :4],
        [[1, 0, 1, 1] if uniform else [1, 0, 0, 1]] * 2,
    )
    if uniform:
        np.testing.assert_array_equal(scene_arrays["directions_wrist_eye"], rays.reshape(4, 2, 3)[:, 1])
        np.testing.assert_allclose(episode["camera_wrist_eye"][:, 2], [0.8, 0.9])
        np.testing.assert_array_equal(episode["mask_wrist_eye"], episode["mask"])
    assert len([key for key in scene_arrays if key.startswith("v")]) == 2
    assert all(update["force_recompute"] for update in updates)
    assert (tmp_path / "browser/index.html").is_file()
    manifest = json.loads((tmp_path / "browser/manifest.js").read_text().split(" = ", 1)[1].rstrip(";\n"))
    assert [case["trial"] for case in manifest["cases"]] == [0, 1]
    assert manifest["cases"][1]["first_training_termination"] == event


def test_replay_rejects_object_arrays():
    with pytest.raises(ValueError, match="Unsupported replay dtype"):
        pack_arrays({"bad": np.array([object()], dtype=object)}, {})
