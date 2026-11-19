# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sample a circular retinal view from the active calibrated D415 raster."""

import math
from html import escape

import numpy as np
import torch
from fovi.sensing.samplers import GridSampler
from PIL import Image

from isaaclab_tasks.contrib.nist.config.camera_cfg import FOVEATED_CAMERA_CFG

_CMF_RANGE = (0.0001, 1.0)
_RESOLUTION_RANGE = (16, 512)

# Viser's native image widget has no pointer events. The adjacent HTML widget
# adds a crosshair to that image and forwards drags through a native text input.
_BIND_GAZE = """
const anchor = this;
const container = anchor.parentElement.parentElement;
const inputSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
let boundImage;
let marker;
const getInput = () => container.querySelector(`label[for="${anchor.dataset.input}"]`)
    ?.closest('div').parentElement.querySelector('input');
function syncMarker() {
    if (!anchor.isConnected) { observer.disconnect(); return; }
    const image = anchor.parentElement.previousElementSibling?.querySelector('img');
    const input = getInput();
    if (!image || !input) return;
    if (image !== boundImage) {
        boundImage = image;
        image.dataset.d415Gaze = '';
        image.style.cssText += '; cursor: crosshair; touch-action: none; user-select: none';
        image.parentElement.style.width = 'fit-content';
        image.parentElement.style.maxWidth = '100%';
        marker = document.createElement('span');
        marker.style.cssText = 'position:absolute; width:16px; height:16px; border:2px solid white;' +
            'border-radius:50%; box-shadow:0 0 0 1px black; transform:translate(-50%,-50%);' +
            'pointer-events:none';
        image.after(marker);
        function drag(event) {
            const rect = image.getBoundingClientRect();
            const u = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
            const v = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
            const field = getInput();
            if (!field) return;
            inputSetter.call(field, `${u.toFixed(4)}, ${v.toFixed(4)}`);
            field.dispatchEvent(new Event('input', {bubbles: true}));
            syncMarker();
        }
        image.addEventListener('pointerdown', event => {
            if (event.button !== 0) return;
            event.preventDefault();
            image.setPointerCapture(event.pointerId);
            drag(event);
        });
        image.addEventListener('pointermove', event => {
            if (image.hasPointerCapture(event.pointerId)) drag(event);
        });
        image.addEventListener('pointerup', event => {
            if (image.hasPointerCapture(event.pointerId)) drag(event);
        });
    }
    const gaze = input.value.split(',').map(Number);
    if (gaze.length === 2 && gaze.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) {
        marker.style.left = `${gaze[0] * 100}%`;
        marker.style.top = `${gaze[1] * 100}%`;
    }
}
const observer = new MutationObserver(syncMarker);
observer.observe(container, {subtree: true, childList: true, attributes: true, attributeFilter: ['value']});
syncMarker();
"""


class FoveatedPreview:
    def __init__(self, gui, pose, commands):
        self.gaze = tuple(pose.get("preview_gaze_uv", (0.5, 0.5)))
        self.cmf_a = float(pose.get("preview_cmf_a", FOVEATED_CAMERA_CFG.cmf_a))
        self.resolution = int(pose.get("preview_foveated_resolution", FOVEATED_CAMERA_CFG.foveated_res))
        if len(self.gaze) != 2 or not all(0 <= coordinate <= 1 for coordinate in self.gaze):
            raise ValueError("Saved gaze must contain two normalized coordinates.")
        if not _CMF_RANGE[0] <= self.cmf_a <= _CMF_RANGE[1]:
            raise ValueError(f"Saved CMF a must be within {_CMF_RANGE}.")
        if not _RESOLUTION_RANGE[0] <= self.resolution <= _RESOLUTION_RANGE[1]:
            raise ValueError(f"Saved foveated resolution must be within {_RESOLUTION_RANGE}.")
        self.dirty = True
        self.frame = None
        self.camera = None
        self.sampler = None
        guide = gui.add_html("")
        gaze = gui.add_text("Gaze (u, v)", f"{self.gaze[0]:.4f}, {self.gaze[1]:.4f}")
        guide.content = (
            '<img alt="" style="display:none" src="data:image/gif;base64,'
            'R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" '
            f'data-input="{escape(gaze._impl.uuid)}" onload="{escape(_BIND_GAZE)}">'
        )
        cmf = gui.add_number("CMF a", self.cmf_a, min=_CMF_RANGE[0], max=_CMF_RANGE[1], step=0.0001)
        resolution = gui.add_number(
            "Foveated resolution", self.resolution, min=_RESOLUTION_RANGE[0], max=_RESOLUTION_RANGE[1], step=1
        )
        self.image = gui.add_image(
            np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8), label="Foveated D415 view", format="png"
        )

        @gaze.on_update
        async def gaze_updated(event):
            if event.client_id is None:
                return
            try:
                u, v = (float(part) for part in event.target.value.split(","))
            except ValueError:
                return
            if 0 <= u <= 1 and 0 <= v <= 1:
                commands.put(("retina", ("gaze", (u, v))))

        @cmf.on_update
        async def cmf_updated(event):
            if event.client_id is not None and math.isfinite(event.target.value):
                commands.put(("retina", ("cmf_a", event.target.value)))

        @resolution.on_update
        async def resolution_updated(event):
            if event.client_id is not None:
                commands.put(("retina", ("resolution", event.target.value)))

    def set_camera_frame(self, frame, camera):
        self.frame = frame.permute(2, 0, 1).unsqueeze(0).contiguous()
        if self.camera != camera:
            self.sampler = None
            self.camera = camera
        self.dirty = True

    def update_setting(self, name, value):
        if name == "cmf_a":
            value = min(max(value, _CMF_RANGE[0]), _CMF_RANGE[1])
        elif name == "resolution":
            value = min(max(value, _RESOLUTION_RANGE[0]), _RESOLUTION_RANGE[1])
        if getattr(self, name) != value:
            setattr(self, name, value)
            if name != "gaze":
                self.sampler = None
            self.dirty = True

    def render(self, output):
        if self.sampler is None:
            cfg = FOVEATED_CAMERA_CFG
            fov = self.camera.field_of_view(cfg.retinal_window_reference_side, cfg.retinal_window_short_side_fraction)
            self.sampler = GridSampler(
                fov,
                self.cmf_a * fov,
                self.resolution,
                device=self.frame.device,
                style=cfg.foveated_style,
                fov_type=cfg.fov_type,
                field_geometry=cfg.field_geometry,
                radius_norm=cfg.radius_norm,
                camera_model=self.camera,
                gaze_convention="pan_tilt",
                mode="bilinear",
                backend="torch",
            )
        u, v = self.gaze
        height, width = self.camera.image_size
        # Keep a drag to the border inside the outermost pixel centers.
        u = min(max(u, 0.5 / width), 1 - 0.5 / width)
        v = min(max(v, 0.5 / height), 1 - 0.5 / height)
        fixation = torch.tensor([[v, u]], device=self.frame.device)
        sampled = self.sampler(self.frame, fixation)[0].transpose(0, 1)
        grid = self.sampler.coords.as_grid(sampled, sample_dim=0)
        image = grid.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        self.image.image = image
        Image.fromarray(image).save(output / "foveated.png")
        self.dirty = False
        return {
            "preview_gaze_uv": self.gaze,
            "preview_cmf_a": self.cmf_a,
            "preview_foveated_resolution": self.resolution,
        }
