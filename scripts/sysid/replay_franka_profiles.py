# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay the Franka SysID suite in Newton and record a synchronized joint review."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#101722"
CYAN, WHITE, MUTED, LINE = "#62dce2", "#f2f6fc", "#b6c8df", "#45566a"
FONT = "DejaVuSans"


def font(size, bold=False):
    return ImageFont.truetype(FONT + ("-Bold" if bold else "") + ".ttf", size)


normal, small, title, heading = font(18), font(16), font(29, True), font(22, True)
JOINT_LABELS = [f"J{i}" for i in range(1, 8)] + ["Hand"]


def review_units(positions):
    return np.concatenate(
        (np.rad2deg(positions[..., :7]), positions[..., 7:].sum(axis=-1, keepdims=True) * 1000), axis=-1
    )


class MotionPanel:
    """Draw offsets relative to the initial command and the first active channel over time."""

    def __init__(self, spec, positions):
        reference = review_units(positions)
        self.center = reference[0]
        self.offset = reference - self.center
        peaks = np.max(np.abs(self.offset), axis=0)
        self.active = peaks > 0.001
        self.hand = bool(self.active[-1])
        self.active_name = ", ".join(np.array(JOINT_LABELS)[self.active])
        self.scale = np.maximum(peaks, np.r_[np.repeat(max(peaks[:7].max(), 1.0), 7), 1.0])
        self.channel = int(np.flatnonzero(self.active)[0])
        self.peak = 0.0
        self.hist_sim = []
        self.hist_ref = []
        self.duration = spec["duration_s"]
        self.base = Image.new("RGB", (1344, 768), BG)
        self.name = Path(spec["file"]).stem
        d = ImageDraw.Draw(self.base)
        d.text((22, 10), "Franka SysID  /  " + self.name, font=title, fill=WHITE)
        d.text((24, 52), spec["purpose"], font=normal, fill=MUTED)
        d.text(
            (24, 730),
            "Newton dynamics   |   Panda with parallel gripper   |   "
            + ("Held-out motion" if spec["split"] == "heldout" else "Fitting motion"),
            font=normal,
            fill=MUTED,
        )
        d.text((982, 18), "Motion review", font=heading, fill=WHITE)
        d.text((982, 122), "Active   " + self.active_name, font=normal, fill=WHITE)
        d.text((982, 164), "Offset from starting pose", font=heading, fill=WHITE)
        d.text((982, 199), "●  Command", font=small, fill=CYAN)
        d.text((1131, 199), "●  Simulation", font=small, fill=WHITE)
        for j, label in enumerate(JOINT_LABELS):
            y = 247 + 34 * j
            d.text((982, y - 12), label, font=normal, fill=CYAN if self.active[j] else MUTED)
            d.line((1051, y, 1193, y), fill=LINE, width=2)
            d.line((1122, y - 9, 1122, y + 9), fill=MUTED)
        ch = self.channel
        self.unit = "mm" if self.hand else "°"
        d.text(
            (982, 548),
            JOINT_LABELS[ch] + (" opening" if self.hand else " angle") + " vs. time",
            font=normal,
            fill=WHITE,
        )
        d.text((982, 575), f"±{self.scale[ch]:.1f}{self.unit} from start", font=small, fill=MUTED)
        self.left, self.right, self.mid, self.half = 985, 1322, 665, 52
        d.rectangle((self.left, 610, self.right, 720), outline=LINE)
        d.line((self.left, self.mid, self.right, self.mid), fill=LINE)
        d.text((982, 729), "0 s", font=small, fill=MUTED)
        d.text((1272, 729), f"{self.duration:g} s", font=small, fill=MUTED)

    def update(self, tick, pos, t):
        sim = review_units(pos) - self.center
        ref = self.offset[tick]
        self.peak = max(self.peak, float(abs(sim[self.active] - ref[self.active]).max()))
        x = self.left + (self.right - self.left) * t / self.duration

        def y(value):
            return self.mid - self.half * np.clip(value / self.scale[self.channel], -1, 1)

        self.hist_sim.append((x, y(sim[self.channel])))
        self.hist_ref.append((x, y(ref[self.channel])))
        self.sim = sim
        self.ref = ref
        self.t = t

    def frame(self, pixels):
        im = self.base.copy()
        im.paste(Image.fromarray(pixels), (0, 80))
        d = ImageDraw.Draw(im)
        d.text((982, 58), f"{self.t:05.2f} / {self.duration:.2f} s", font=heading, fill=CYAN)
        d.rectangle((982, 100, 1322, 106), fill=LINE)
        d.rectangle((982, 100, 982 + 340 * self.t / self.duration, 106), fill=CYAN)
        for j, value in enumerate(self.sim):
            y = 247 + 34 * j
            for v, dy, color in ((self.ref[j], -4, CYAN), (value, 4, WHITE)):
                x = 1122 + 68 * np.clip(v / self.scale[j], -1, 1)
                d.ellipse((x - 3, y + dy - 3, x + 3, y + dy + 3), fill=color)
            d.text((1206, y - 12), f"{value:+.2f}" + (" mm" if j == 7 else "°"), font=normal, fill=WHITE)
        d.text((982, 510), f"Peak active tracking error   {self.peak:.2f}{self.unit}", font=normal, fill=WHITE)
        if len(self.hist_sim) > 1:
            d.line(self.hist_ref, fill=CYAN, width=3)
            d.line(self.hist_sim, fill=WHITE, width=1)
        return im

    def show_live(self, imgui):
        imgui.text(self.name)
        imgui.progress_bar(self.t / self.duration, (-1, 0), f"{self.t:.2f} / {self.duration:g} s")
        imgui.text("Active: " + self.active_name)
        imgui.text("Offsets       Command     Simulation")
        for j, label in enumerate(JOINT_LABELS):
            unit = "mm" if j == 7 else "deg"
            imgui.text(f"{label:4s}         {self.ref[j]:+7.2f}      {self.sim[j]:+7.2f} {unit}")
        imgui.text(f"Peak active error: {self.peak:.2f} {self.unit}")
        imgui.text(f"{JOINT_LABELS[self.channel]} vs. time   |   cyan: command   white: sim")
        origin = imgui.get_cursor_screen_pos()
        width = max(1, imgui.get_content_region_avail().x)
        height = 55
        draw = imgui.get_window_draw_list()
        for history, color, thickness in (
            (self.hist_ref, (0.38, 0.86, 0.89, 1), 3),
            (self.hist_sim, (1, 1, 1, 1), 1),
        ):
            if len(history) > 1:
                points = [
                    (
                        origin.x + (x - self.left) * width / (self.right - self.left),
                        origin.y + height * (1 + (y - self.mid) / self.half) / 2,
                    )
                    for x, y in history
                ]
                draw.add_polyline(points, imgui.get_color_u32(color), 0, thickness)
        imgui.dummy((width, height))


def set_review_view(sim, robot, hand_only):
    positions = robot.data.body_link_pos_w.torch[0]
    if hand_only:
        tips = [robot.body_names.index(name) for name in ("panda_leftfinger", "panda_rightfinger")]
        center = positions[tips].mean(dim=0).cpu().numpy() + [0, 0, -0.025]
        # Look across the opening so both fingers remain visible throughout the stroke.
        eye = center + [0.22, 0.25, 0.04]
    else:
        base = positions[robot.body_names.index("panda_link0")]
        hand = positions[robot.body_names.index("panda_hand")]
        center = ((base + hand) / 2).cpu().numpy() + [0, 0, 0.04]
        eye = center + [0.87, -1.08, 0.45]
    sim.set_camera_view(tuple(eye), tuple(center))


def load_commands(csv_file, joint_names, duration, dt):
    """Resample the generated position references at the simulation timestamps."""
    with csv_file.open() as stream:
        if stream.readline().strip().split(",") != ["time_s", *joint_names]:
            raise ValueError(f"Unexpected joint order in {csv_file}")
        data = np.loadtxt(stream, delimiter=",")
    t = np.arange(round(duration / dt) + 1) * dt
    times = data[:, 0]
    if times[0] != 0 or not np.isclose(times[-1], duration) or np.any(np.diff(times) <= 0):
        raise ValueError(f"Invalid time base in {csv_file}")
    return np.column_stack([np.interp(t, times, col) for col in data[:, 1:].T]).astype(np.float32)


def record(sim, scene, robot, viewer, panel, cmd, inverse, destination, frame_stride):
    import torch

    robot.write_joint_position_to_sim_index(position=cmd[:1])
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(cmd[:1]))
    robot.reset()
    sim.forward()
    set_review_view(sim, robot, panel.hand)
    dt = sim.get_physics_dt()
    buf = None
    states = []
    with TemporaryDirectory(dir=destination.parent) as ongoing:
        partial = Path(ongoing) / destination.name
        with subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1344x768",
                "-framerate",
                "25",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "4",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(partial),
            ],
            stdin=subprocess.PIPE,
        ) as encoder:
            for i in range(len(cmd) - 1):
                if not sim.is_running():
                    raise RuntimeError("Newton viewer closed during replay")
                if i % frame_stride == 0:
                    actual = robot.data.joint_pos.torch[0].cpu().numpy()[inverse]
                    panel.update(i, actual, i * dt)
                    sim.render()
                    buf = viewer.get_frame(target_image=buf, render_ui=False)
                    encoder.stdin.write(panel.frame(buf.numpy()).tobytes())
                    states.append(actual)
                robot.actuators.target_command.set_position_index(value=cmd[i : i + 1])
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(dt)
        if encoder.returncode:
            raise RuntimeError(f"FFmpeg exited with status {encoder.returncode}")
        active = np.ptp(cmd.cpu().numpy()[:, inverse], axis=0) > 1e-5
        if not np.isfinite(states).all() or np.any(np.ptp(states, axis=0)[active] < 1e-4):
            raise RuntimeError(f"Incomplete simulated motion in {destination.stem}")
        partial.replace(destination)


def main():
    import torch
    import warp as wp

    wp.config.enable_backward = False
    from generate_franka_profiles import JOINT_NAMES

    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import instantiate

    from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("codex_reports/videos/sysid_replay"))
    parser.add_argument("--motion", action="append", help="Replay a named profile (repeatable)")
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    manifest = json.loads((args.profiles_dir / "manifest.json").read_text())
    if tuple(manifest["joint_names"]) != JOINT_NAMES:
        parser.error("Expected the joint names from generate_franka_profiles.py")
    requested = set(args.motion or ())
    profiles = [p for p in manifest["profiles"] if not requested or Path(p["file"]).stem in requested]
    missing = requested.difference(Path(p["file"]).stem for p in profiles)
    if missing:
        parser.error("Unknown motion(s): " + ", ".join(sorted(missing)))
    args.output.mkdir(parents=True, exist_ok=True)
    cfg, _ = resolve_task_config(
        "IsaacContrib-Factory-Variant-Camera-Franka", "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    cfg.scene.num_envs = 1
    for name in ("eye", "wrist_eye", "depth_eye", "assembly_contact"):
        if hasattr(cfg.scene, name):
            setattr(cfg.scene, name, None)
    for visualizer in (
        cfg.sim.visualizer_cfgs if isinstance(cfg.sim.visualizer_cfgs, list) else [cfg.sim.visualizer_cfgs]
    ):
        visualizer.window.size = (960, 640)
        visualizer.window.fps = 250

    with launch_simulation(cfg, args):
        sim = SimulationContext(cfg.sim)
        scene = instantiate(cfg.scene)
        sim.reset()
        robot = scene["robot"]
        order = [JOINT_NAMES.index(name) for name in robot.joint_names]
        inverse = np.argsort(order)
        dt = sim.get_physics_dt()
        frame_stride = round(1 / (25 * dt))
        if not np.isclose(frame_stride * dt, 1 / 25):
            raise ValueError("The physics timestep must divide the 25 fps frame interval")
        # Read back the Newton viewport without the interactive control widgets.
        viewer = sim.visualizers[0]._viewer
        panel = None

        def draw_live(imgui):
            if panel is not None and panel.hist_ref:
                panel.show_live(imgui)

        viewer.register_ui_callback(draw_live, position="side")
        for spec in profiles:
            csv_file = args.profiles_dir / spec["file"]
            positions = load_commands(csv_file, JOINT_NAMES, spec["duration_s"], dt)
            cmd = torch.as_tensor(positions[:, order].copy(), device=sim.device)
            panel = MotionPanel(spec, positions)
            viewer.renderer.set_title("Franka SysID  /  " + csv_file.stem)
            destination = args.output / csv_file.with_suffix(".mp4").name
            record(sim, scene, robot, viewer, panel, cmd, inverse, destination, frame_stride)
            print(f"Recorded {destination}", flush=True)


if __name__ == "__main__":
    main()
