# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay frozen gear/reset starts with PPO motor actions and learned camera gaze.

Adapted from the original report recorder; the original snapshot stays unchanged.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import newton
import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.io import load_yaml

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_visual_cfg import FactoryFoveatedOraclePPORunnerCfg
from isaaclab_tasks.contrib.nist.config.agents.visual_models import VisualRecurrentModel
from isaaclab_tasks.contrib.nist.mdp.grasp import grasp_fixation_context
from isaaclab_tasks.contrib.nist.mdp.vision import fixation_position_w
from isaaclab_tasks.utils import load_cfg_from_registry, resolve_presets

from alpha_nist_tools.report.saved_config import load_saved_field
from alpha_nist_tools.report.termination_audit import TerminationAudit, finite_json, summarize
from alpha_nist_tools.tasks import DEFAULT_TASK, TASKS


class Recorder:
    """Render a presentation camera from the policy renderer's synchronized visual bank."""

    def __init__(self, env, cases, output, checkpoint_iteration):
        self.browser = None
        self.env, self.cases, self.output = env, cases, output
        self.iteration = checkpoint_iteration
        self.eye = env.scene["eye"]
        self.renderer = self.eye._renderer
        self.width, self.height = 384, 288
        # This auxiliary pinhole camera is only for the report, never a policy input.
        pos = np.array([1.05, -0.65, 0.65])
        target = np.array([0.55, 0, 0.12])
        backward = pos - target
        backward /= np.linalg.norm(backward)
        right = np.cross([0, 0, 1], backward)
        right /= np.linalg.norm(right)
        up = np.cross(backward, right)
        quat = Rotation.from_matrix(np.column_stack([right, up, backward])).as_quat()
        transforms = np.zeros((env.num_envs, 7), dtype=np.float32)
        transforms[:, :3] = env.scene.env_origins.cpu().numpy() + pos
        transforms[:, 3:] = quat
        self.transforms = wp.array(transforms, dtype=wp.transformf, device=env.device)
        self.rays = newton.sensors.SensorCamera.compute_camera_rays_pinhole(
            self.width, self.height, camera_fov=0.85, device=env.device
        ).reshape((self.height, self.width, 1, 2))
        self.pixels = wp.empty((env.num_envs, self.height, self.width), dtype=wp.uint32, device=env.device)
        self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
        self.small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        self.active = [True] * len(cases)
        self.frame_counts = [0] * len(cases)
        self.processes = []
        self.logs = []
        self.step = 0
        for case in cases:
            stem = case["id"]
            log = (output / f"{stem}.ffmpeg.log").open("w")
            self.logs.append(log)
            command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "848x496",
                "-framerate",
                str(1 / env.step_dt),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output / f"{stem}.mp4"),
            ]
            self.processes.append(subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log))

    def capture(self, indices, terminal=False):
        if not indices:
            return
        if self.browser is not None:
            self.browser.step = self.step
            self.browser.capture(indices, terminal=terminal)
        if terminal:
            # Refresh terminal geometry without changing the executed policy gaze.
            self.eye.update(0.0, force_recompute=True)
        retinal = self.eye.data.output["rgb"]
        retinal = retinal.torch if hasattr(retinal, "torch") else retinal
        self.renderer.newton_sensor.update(
            self.renderer.backend.state_0,
            self.transforms,
            self.rays,
            color_image=self.pixels,
            clear_data=newton.sensors.SensorCamera.ClearData(clear_color=0xFFEEEEEE),
        )
        overview = wp.to_torch(self.pixels).view(torch.uint8).reshape(self.env.num_envs, self.height, self.width, 4)
        overview = overview[indices, :, :, :3].cpu().numpy()
        retinal = retinal[indices, :, :, :3].cpu().numpy()
        gate = grasp_fixation_context(self.env)
        error = self.env.action_manager.get_term("gaze").fixation_error(fixation_position_w(self.env)).rad2deg()
        for local, index in enumerate(indices):
            case = self.cases[index]
            canvas = Image.new("RGB", (848, 496), "#111827")
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (12, 8), f"{case['variant']}  |  {case['reset']}  |  step {self.step}", font=self.font, fill="white"
            )
            # Newton's pinhole ray utility already uses upright image row order.
            canvas.paste(Image.fromarray(overview[local]).resize((576, 432)), (0, 36))
            canvas.paste(Image.fromarray(retinal[local]).resize((256, 256), Image.Resampling.NEAREST), (584, 72))
            draw.text((592, 44), "Policy retina 128 x 128", font=self.small, fill="white")
            target = "goal" if gate.grasped[index] else "piece"
            draw.text((592, 326), "Learned camera gaze", font=self.small, fill="#7dd3fc")
            draw.text((592, 348), f"Oracle: {target} | {error[index]:.1f} deg", font=self.small, fill="white")
            draw.text((592, 368), f"Checkpoint {self.iteration}", font=self.small, fill="white")
            draw.text((592, 392), f"{self.step * self.env.step_dt:.2f} s | real-time", font=self.small, fill="white")
            status = case.get("outcome", "Running") if terminal else "Running"
            draw.text((12, 473), f"Scene view (observer only)   |   {status}", font=self.small, fill="white")
            self.processes[index].stdin.write(canvas.tobytes())
            self.frame_counts[index] += 1
            if self.step == 0:
                canvas.save(self.output / f"{case['id']}-poster.jpg")
                Image.fromarray(retinal[local]).save(self.output / f"{case['id']}-retina.png")
            if terminal:
                case["terminal_gaze_error_deg"] = float(error[index])
                case["terminal_grasp_latched"] = bool(gate.grasped[index])
                canvas.save(self.output / f"{case['id']}-final.jpg")
                # Half-second endpoint hold is explicitly outside simulation time.
                for _ in range(12):
                    self.processes[index].stdin.write(canvas.tobytes())
                    self.frame_counts[index] += 1

    def close(self):
        if self.browser is not None:
            self.browser.close()
        for i, process in enumerate(self.processes):
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"Video encoding failed for {self.cases[i]['id']}")
            self.logs[i].close()
            self.cases[i]["video_frames"] = self.frame_counts[i]


def main():  # noqa: C901 - Linear capture protocol preserves initialization/cleanup order.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dino_checkpoint", type=Path, required=True)
    parser.add_argument("--reset_bank", type=Path, required=True)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument(
        "--format",
        choices=("video", "browser", "both"),
        default="video",
        help="Browser stores geometry and poses for standalone WebGL replay",
    )
    parser.add_argument("--all_tasks", action="store_true", help="Capture every assembly variant in the reset bank")
    parser.add_argument("--trials", type=int, default=1, help="Distinct accepted reset states per task/reset cell")
    parser.add_argument("--exclude_reset", nargs="*", default=[], help="Reset categories to omit explicitly")
    parser.add_argument(
        "--episode_mode",
        choices=("training", "fixed"),
        default="training",
        help="Fixed: retain termination events but only reset on timeout or invalid solver state",
    )
    add_launcher_args(parser)
    parser.set_defaults(visualizer="none")
    args = parser.parse_args()
    recorder_source = Path(__file__).read_bytes()
    audit_source = Path(__file__).with_name("termination_audit.py").read_bytes()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.trials < 1:
        parser.error("--trials must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    task = args.task
    if task != DEFAULT_TASK and args.format != "browser":
        parser.error("Uniform camera capture currently supports --format browser")
    cfg = resolve_presets(load_cfg_from_registry(task, "env_cfg_entry_point"))
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cuda:0"
    cfg.seed = args.seed
    cfg.observations.vision.tokens.params["reference"] = str(args.dino_checkpoint.resolve())

    saved = load_yaml(str(args.checkpoint.parent / "params/agent.yaml"))
    camera_names = tuple(cfg.observations.vision.tokens.params.get("camera_names", ("eye",)))
    # Replay the saved raster, including square uniform frames from older runs.
    for name in camera_names:
        camera_cfg = getattr(cfg.scene, name)
        logged = (
            load_saved_field(args.checkpoint.parent / "params/env.yaml", "scene", name) if task != DEFAULT_TASK else {}
        )
        if logged:
            camera_cfg.width, camera_cfg.height = logged["width"], logged["height"]
        keys = ("offset", "camera_calibration") if task != DEFAULT_TASK else ()
        current = camera_cfg.to_dict()
        for key in keys:
            if json.loads(json.dumps(current[key], default=list)) != logged[key]:
                raise ValueError(f"Saved camera differs from runtime: {name}.{key}")
    model_cfg = saved["actor"].copy()
    model_cfg.pop("class_name", None)
    # W&B strips callable class identifiers from the logged configuration.
    model_cfg["distribution_cfg"]["class_name"] = FactoryFoveatedOraclePPORunnerCfg().actor.distribution_cfg.class_name
    with launch_simulation(cfg, args):
        raw = gym.make(task, cfg=cfg)
        env = RslRlVecEnvWrapper(raw)
        base = raw.unwrapped
        recorder = None
        try:
            obs = env.get_observations()
            bank = base.event_manager.get_term_cfg("reset_strategies").func
            frozen = torch.load(args.reset_bank, map_location=base.device, weights_only=True)
            for key in ("reset_assets", "variant_names", "state_tag_names"):
                if list(getattr(bank, key)) != list(frozen[key]):
                    raise ValueError(f"Incompatible frozen reset-bank metadata: {key}")
            if bank.state_data.shape != frozen["state_data"].shape:
                raise ValueError("Incompatible frozen reset-bank dimensions")
            bank.state_data.copy_(frozen["state_data"])
            bank.state_cell_indices.copy_(frozen["state_cell_indices"])
            bank.sampled_slots.fill_(-1)
            bank.success_monitor = None
            bank._sampler = None
            cases, slots = [], []
            if set(args.exclude_reset) - set(bank.state_tag_names):
                raise ValueError("Unknown excluded reset category")
            variants = (
                bank.variant_names if args.all_tasks else ("gear_mesh_small", "gear_mesh_medium", "gear_mesh_large")
            )
            for variant in variants:
                for reset in bank.state_tag_names:
                    if reset in args.exclude_reset:
                        continue
                    cell = bank.state_tag_names.index(reset) * len(bank.variant_names) + bank.variant_names.index(
                        variant
                    )
                    candidates = torch.nonzero(bank.state_cell_indices == cell).flatten()
                    if not len(candidates):
                        if args.all_tasks:
                            raise ValueError(f"No accepted states for requested cell: {variant} {reset}")
                        print(f"UNAVAILABLE {variant} {reset}", flush=True)
                        continue
                    if len(candidates) < args.trials:
                        raise ValueError(f"Insufficient distinct states for {variant} {reset}: {len(candidates)}")
                    for trial in range(args.trials):
                        slot = int(candidates[trial])
                        slots.append(slot)
                        suffix = f"-trial-{trial}" if args.trials > 1 else ""
                        cases.append(
                            {
                                "id": f"{variant}-{reset}{suffix}",
                                "variant": variant,
                                "reset": reset,
                                "trial": trial,
                                "slot": slot,
                                "cell": cell,
                                "available_states": len(candidates),
                                "trace": [],
                            }
                        )
            if not cases or len(cases) > args.num_envs:
                raise RuntimeError("Insufficient evaluation environments")
            # Override only this full reset to replay predetermined bank entries through
            # the normal reset lifecycle (history, counters, variant synchronization).
            sampler = bank._sample_marginally_balanced
            planned = torch.tensor((slots * (args.num_envs // len(slots) + 1))[: args.num_envs], device=base.device)
            bank._sample_marginally_balanced = lambda count: (None, planned[:count])
            obs, _ = env.reset()
            bank._sample_marginally_balanced = sampler
            if not args.all_tasks and args.trials == 1 and not args.exclude_reset and slots != frozen["selected_slots"]:
                raise ValueError("Frozen bank selects different gear/reset starts")
            shutil.copy2(args.reset_bank, args.output / "reset-bank.pt")
            shutil.copy2(args.checkpoint.parent / "params/agent.yaml", args.output / "agent.yaml")
            model = VisualRecurrentModel(
                obs, {"play": ["proprio", "vision"]}, "play", env.num_actions, **copy.deepcopy(model_cfg)
            )
            model = model.to(env.device).eval()
            model.load_state_dict(checkpoint["actor_state_dict"], strict=True)
            progress_term = base.termination_manager.get_term_cfg("progress_context")
            progress = progress_term.func
            progress(base, **progress_term.params)
            for index, case in enumerate(cases):
                case["initial_success"] = bool(progress.is_success[index])
                case["initial_xy_m"] = float(progress.xy_distance[index])
                case["initial_z_m"] = float(progress.z_distance[index])
                case["initial_tilt_rad"] = float(progress.euler_xy_diff[index])
            if args.format == "browser":
                from alpha_nist_tools.browser_replay import BrowserRecorder

                recorder = BrowserRecorder(base, cases, args.output, checkpoint["iter"], camera_names=camera_names)
            else:
                recorder = Recorder(base, cases, args.output, checkpoint["iter"])
                if args.format == "both":
                    from alpha_nist_tools.browser_replay import BrowserRecorder

                    recorder.browser = BrowserRecorder(base, cases, args.output, checkpoint["iter"])
            browser_recorder = recorder if args.format == "browser" else getattr(recorder, "browser", None)
            if browser_recorder is not None:
                browser_recorder.manifest.update(
                    run_id=args.run_id,
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    reset_bank_sha256=hashlib.sha256(args.reset_bank.read_bytes()).hexdigest(),
                    seed=args.seed,
                )
            original_reset = base._reset_idx
            gate = grasp_fixation_context(base)
            gaze = base.action_manager.get_term("gaze") if task == DEFAULT_TASK else None

            robot = base.scene["robot"]
            mount_error = 0.0
            joint_cfg = base.termination_manager.get_term_cfg("abnormal").params["asset_cfg"]
            joint_ids = joint_cfg.joint_ids
            joint_names = [robot.joint_names[j] for j in joint_ids]

            def measurements():
                # Read in batches before any reset, including joint and contact diagnostics.
                nonlocal mount_error
                if "wrist_eye" in camera_names:
                    from isaaclab.utils.math import combine_frame_transforms

                    wrist = base.scene["wrist_eye"]
                    hand = robot.body_names.index("panda_hand")
                    position, orientation = combine_frame_transforms(
                        robot.data.body_pos_w[:, hand],
                        robot.data.body_quat_w[:, hand],
                        torch.tensor(wrist.cfg.offset.pos, device=base.device).expand(base.num_envs, -1),
                        torch.tensor(wrist.cfg.offset.rot, device=base.device).expand(base.num_envs, -1),
                    )
                    error = (wrist.data.pos_w.torch - position).abs().amax().item()
                    mount_error = max(mount_error, error)
                    if error > 1e-4 or not torch.allclose(
                        (wrist.data.quat_w_opengl.torch * orientation).sum(-1).abs(),
                        torch.ones(base.num_envs, device=base.device),
                        atol=1e-5,
                    ):
                        raise RuntimeError("Wrist replay camera does not match the current hand pose")
                velocity = robot.data.joint_vel.torch[:, joint_ids].cpu().numpy()
                limits = robot.data.soft_joint_vel_limits.torch[:, joint_ids].cpu().numpy()
                forces = base.scene["assembly_contact"].data.force_matrix_w.torch
                force = forces.norm(dim=-1).flatten(start_dim=1).max(dim=1).values.cpu().tolist()
                held = (base.scene["held_asset"].data.root_pos_w.torch - base.scene.env_origins).cpu().tolist()
                xy, z, tilt = (
                    x.cpu().tolist() for x in (progress.xy_distance, progress.z_distance, progress.euler_xy_diff)
                )
                success, grasped = progress.is_success.cpu().tolist(), gate.grasped.cpu().tolist()
                gaze_error = (
                    gaze.fixation_error(fixation_position_w(base)).rad2deg().cpu().tolist()
                    if gaze is not None
                    else [None] * len(cases)
                )
                result = []
                for i in range(len(cases)):
                    ratio = np.abs(velocity[i]) / limits[i]
                    worst = int(np.argmax(ratio))
                    result.append(
                        dict(
                            xy_m=xy[i],
                            z_m=z[i],
                            tilt_rad=tilt[i],
                            success=success[i],
                            grasp_latched=grasped[i],
                            gaze_error_deg=gaze_error[i],
                            assembly_contact_force_n=force[i],
                            held_position_m=held[i],
                            joint_velocity_rad_s=velocity[i].tolist(),
                            joint_velocity_limits_rad_s=limits[i].tolist(),
                            worst_joint=joint_names[worst],
                            worst_joint_speed_rad_s=float(abs(velocity[i, worst])),
                            worst_joint_limit_rad_s=float(limits[i, worst]),
                            worst_joint_limit_ratio=float(ratio[worst]),
                        )
                    )
                return result

            audit = TerminationAudit(
                base.termination_manager, cases, recorder.active, measurements, lambda: recorder.step, args.episode_mode
            )
            audit.install()

            def capture_terminal(env_ids):
                ids = [int(i) for i in env_ids if int(i) < len(cases) and recorder.active[int(i)]]
                safe = [i for i in ids if i not in audit.hard_stops]
                recorder.capture(safe, terminal=True)
                for i in ids:
                    # Never export invalid poses; the last finite frame precedes the hard stop.
                    cases[i].update(
                        terminal_step=recorder.step - (i in audit.hard_stops),
                        capture_end_step=recorder.step,
                        capture_end_reason="solver_reset_required"
                        if i in audit.hard_stops
                        else ("time_out" if args.episode_mode == "fixed" else "training_termination"),
                    )
                    recorder.active[i] = False
                original_reset(env_ids)

            base._reset_idx = capture_terminal
            with torch.inference_mode():
                recorder.capture(list(range(len(cases))))
                print("RECORDING_READY", json.dumps(dict(cases=len(cases), mode=args.episode_mode)), flush=True)
                for step in range(1, args.steps + 1):
                    recorder.step = step
                    actions = model(obs)
                    if not torch.isfinite(actions).all():
                        raise RuntimeError("Nonfinite policy action; stopped without exporting invalid state")
                    obs, _, dones, _ = env.step(actions)
                    model.reset(dones)
                    recorder.capture([i for i, a in enumerate(recorder.active) if a])
                    if step % 50 == 0:
                        print(f"RECORDING_STEP {step} active={sum(recorder.active)}", flush=True)
                    if not any(recorder.active):
                        break
                for i, active in enumerate(recorder.active):
                    if active:
                        cases[i].update(
                            terminal_step=args.steps,
                            capture_end_step=args.steps,
                            capture_end_reason="recording_horizon",
                        )
                        recorder.capture([i], terminal=True)
            audit.restore()
            comparison = summarize(cases, step_dt=base.step_dt, horizon_steps=args.steps)
            (args.output / "reset-comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False))
            base._reset_idx = original_reset
            recorder.close()
            recorder = None
            result = {
                "episode_mode": args.episode_mode,
                "horizon_steps": args.steps,
                "reset_comparison": comparison,
                "joint_names": joint_names,
                "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                "run_id": args.run_id,
                "task": task,
                "deterministic_policy": True,
                "gaze_mode": "learned_oracle" if gaze is not None else "fixed_camera",
                "reset_bank_sha256": hashlib.sha256(args.reset_bank.read_bytes()).hexdigest(),
                "recorder_sha256": hashlib.sha256(recorder_source).hexdigest(),
                "termination_audit_sha256": hashlib.sha256(audit_source).hexdigest(),
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_iteration": checkpoint["iter"],
                "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "seed": args.seed,
                "num_envs": args.num_envs,
                "step_dt": base.step_dt,
                "state_bank_size": len(bank.state_data),
                "selection": (
                    f"first {args.trials} distinct accepted slots per selected task/reset cell "
                    "from the original frozen bank"
                ),
                "all_tasks": args.all_tasks,
                "trials_per_cell": args.trials,
                "excluded_resets": args.exclude_reset,
                "model_cfg": model_cfg,
                "camera": cfg.scene.eye.to_dict(),
                "cameras": {name: getattr(cfg.scene, name).to_dict() for name in camera_names},
                "wrist_mount_max_error_m": mount_error if "wrist_eye" in camera_names else None,
                "cases": cases,
            }
            (args.output / "record_ppo_snapshot.py").write_bytes(recorder_source)
            (args.output / "termination_audit.py").write_bytes(audit_source)
            traces = {case["id"]: case.pop("trace") for case in cases}
            trace_data = gzip.compress(
                json.dumps(finite_json(traces), separators=(",", ":"), allow_nan=False).encode(), mtime=0
            )
            (args.output / "traces.json.gz").write_bytes(trace_data)
            result["trace_file"] = "traces.json.gz"
            result["trace_sha256"] = hashlib.sha256(trace_data).hexdigest()
            (args.output / "evaluation.json").write_text(
                json.dumps(finite_json(result), indent=2, default=str, allow_nan=False)
            )
            print("EVALUATION_COMPLETE", json.dumps(comparison["overall"]), flush=True)
        finally:
            if recorder is not None:
                recorder.close()
            env.close()


if __name__ == "__main__":
    main()
