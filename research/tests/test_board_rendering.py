# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in real-scene rendering regression; requires CUDA and the OVRTX extra."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.mark.skipif(os.environ.get("ALPHANIST_RENDER_TESTS") != "1", reason="Opt-in GPU renderer validation")
@pytest.mark.kitless
@pytest.mark.ov
def test_warp_and_ovrtx_render_the_same_placed_parts(tmp_path):
    output = Path(os.environ.get("ALPHANIST_RENDER_OUTPUT", tmp_path))
    reports = {}
    for renderer in ("newton_warp", "ovrtx"):
        directory = output / renderer
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "alpha_nist_tools.render_boards",
                "--renderer",
                renderer,
                "--all",
                "--output",
                str(directory),
                "--visualizer",
                "none",
                "--device",
                "cuda:0",
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        (output / f"{renderer}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, (result.stdout + result.stderr)[-8000:]
        reports[renderer] = json.loads((directory / "report.json").read_text())
    warp, ovrtx = reports["newton_warp"], reports["ovrtx"]
    for key in warp["poses"]:
        np.testing.assert_allclose(warp["poses"][key], ovrtx["poses"][key], atol=1e-7)
    assert [case["assembly"] for case in warp["cases"]] == [case["assembly"] for case in ovrtx["cases"]]
    for case in warp["cases"]:
        name = case["assembly"]
        first = np.asarray(Image.open(output / f"newton_warp/{name}-mask.png")) > 0
        second = np.asarray(Image.open(output / f"ovrtx/{name}-mask.png")) > 0
        overlap = (first & second).sum() / (first | second).sum()
        assert overlap > 0.95, (name, overlap)
