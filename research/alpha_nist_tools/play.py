# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded teacher/student playback with retinal snapshots and recurrent resets."""

from __future__ import annotations

import argparse
import copy
import faulthandler
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from rsl_rl.utils import resolve_callable

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.io import load_yaml
from isaaclab.utils.math import combine_frame_transforms, quat_apply

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import assembly_variant_context
from isaaclab_tasks.utils import load_cfg_from_registry, resolve_presets

from .report.saved_config import load_saved_field
from .tasks import TASKS, UNIFORM_TASKS


def visual_model_config(saved, default):
    """Restore identifiers omitted by W&B without changing saved model dimensions."""
    defaults = default.to_dict()
    config = copy.deepcopy(saved or defaults)
    config["class_name"] = defaults["class_name"]
    distribution = config.get("distribution_cfg")
    if distribution is not None and not distribution.get("class_name"):
        distribution["class_name"] = defaults["distribution_cfg"]["class_name"]
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, help="Explicit camera task, required for uniform-baseline checkpoints")
    parser.add_argument("--state_only", action="store_true", help="Validate the original teacher without a camera.")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--num_envs", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dino_checkpoint")
    parser.add_argument("--train_resets", action="store_true")
    parser.add_argument("--traceback_timeout", type=int, default=0, help="Dump Python stacks during slow startup.")
    parser.add_argument(
        "--reset_every", type=int, default=0, help="Force full resets to check camera and recurrent state."
    )
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.traceback_timeout:
        faulthandler.dump_traceback_later(args.traceback_timeout, repeat=True)
    if args.steps <= 0 or args.num_envs <= 0 or args.reset_every < 0:
        parser.error("steps and num_envs must be positive, and reset_every nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    task = "IsaacContrib-Factory-Variant-Franka" if args.state_only else "IsaacEye-AlphaNIST-FixedGaze-Franka"
    policy_state = checkpoint.get("student_state_dict", checkpoint.get("actor_state_dict", {}))
    learned_gaze = policy_state.get("distribution.std_param", torch.empty(0)).numel() == 10
    if learned_gaze and not args.state_only:
        task = "IsaacEye-AlphaNIST-Foveated-Franka"
    if args.task:
        if args.state_only:
            parser.error("--task cannot be combined with --state_only")
        task = args.task
    uniform = task in UNIFORM_TASKS
    cfg = resolve_presets(load_cfg_from_registry(task, "env_cfg_entry_point"))
    if uniform:
        camera_names = cfg.observations.vision.tokens.params["camera_names"]
        size_cfg = args.checkpoint.parent / "params" / "env.yaml"
        positions = policy_state.get("fusion.position_embedding")
        legacy_rasters = positions is not None and positions.shape[0] == 64 * len(camera_names)
        for name in camera_names:
            camera = getattr(cfg.scene, name)
            if legacy_rasters:
                camera.width = camera.height = 128
            if size_cfg.exists():
                try:
                    width = load_saved_field(size_cfg, "scene", name, "width")
                    height = load_saved_field(size_cfg, "scene", name, "height")
                except StopIteration:
                    continue
                camera.width, camera.height = width, height
    if not args.train_resets:
        cfg.play_mode()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cuda:0"
    cfg.seed = 42
    if args.dino_checkpoint:
        reference = Path(args.dino_checkpoint).expanduser()
        cfg.observations.vision.tokens.params["reference"] = (
            str(reference.resolve()) if reference.is_dir() else args.dino_checkpoint
        )
    saved_cfg = args.checkpoint.parent / "params" / "agent.yaml"
    saved_agent = {}
    if saved_cfg.exists():
        saved_agent = load_yaml(str(saved_cfg))
    visual_ppo = any(key.startswith("fusion.") for key in checkpoint.get("actor_state_dict", {}))
    if args.state_only or ("student_state_dict" not in checkpoint and not visual_ppo):
        model_cfg = FactoryVariantPPORunnerCfg().actor.to_dict()
        groups = ["policy", "perception"]
        state_key = "actor_state_dict"
    else:
        from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_visual_cfg import (
            FactoryFoveatedOracleDaggerRunnerCfg,
            FactoryVisualPPORunnerCfg,
            VisualRecurrentModelCfg,
        )

        role = "actor" if visual_ppo else "student"
        default = FactoryVisualPPORunnerCfg().actor if visual_ppo else VisualRecurrentModelCfg()
        if learned_gaze and role == "student":
            default = FactoryFoveatedOracleDaggerRunnerCfg().student
        model_cfg = visual_model_config(saved_agent.get(role), default)
        groups = ["proprio", "vision"]
        state_key = f"{role}_state_dict"
    with launch_simulation(cfg, args):
        raw_env = gym.make(task, cfg=cfg)
        env = RslRlVecEnvWrapper(raw_env)
        try:
            obs = env.get_observations()
            model_class = resolve_callable(model_cfg.pop("class_name"))
            model = model_class(obs, {"play": groups}, "play", env.num_actions, **model_cfg).to(env.device).eval()
            model.load_state_dict(checkpoint[state_key], strict=True)
            reward_sum, resets = 0.0, 0
            step_times = []
            fixation_trace = []
            mount_error = 0.0
            wrist_names = cfg.observations.vision.tokens.params.get("camera_names", ()) if not args.state_only else ()
            for step in range(args.steps):
                if args.reset_every and step and step % args.reset_every == 0:
                    obs, _ = env.reset()
                    model.reset()
                    resets += env.num_envs
                if not args.state_only and step in (0, args.steps - 1):
                    from isaaclab_tasks.contrib.nist.mdp.grasp import grasp_fixation_context
                    from isaaclab_tasks.contrib.nist.mdp.vision import fixation_position_w

                    eye = raw_env.unwrapped.scene["eye"]
                    images = eye.data.output[eye.cfg.data_types[0]]
                    images = images.torch if hasattr(images, "torch") else images
                    names = assembly_variant_context(raw_env.unwrapped)
                    ids = names.variant_ids.cpu().tolist()
                    positions = eye.data.pos_w.torch
                    orientations = eye.data.quat_w_opengl.torch
                    direction = fixation_position_w(raw_env.unwrapped) - positions
                    direction = torch.nn.functional.normalize(direction, dim=-1)
                    forward = quat_apply(orientations, direction.new_tensor((0, 0, -1)).expand_as(direction))
                    alignment = (forward * direction).sum(-1)
                    if not learned_gaze and not uniform and not torch.all(alignment > 0.99999):
                        raise RuntimeError(f"Camera is not aligned with its fixation point: {alignment.min().item()}")
                    (args.output / f"fixation_{step:04d}.json").write_text(
                        json.dumps(
                            {
                                "variant_ids": ids,
                                "axis_fixation_cosine": alignment.cpu().tolist(),
                                "grasped": grasp_fixation_context(raw_env.unwrapped).grasped.cpu().tolist(),
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                    columns = min(5, len(images))
                    canvas = Image.new("RGB", (columns * 256, ((len(images) + columns - 1) // columns) * 280))
                    draw = ImageDraw.Draw(canvas)
                    for index, frame in enumerate(images.cpu().numpy()):
                        x, y = (index % columns) * 256, (index // columns) * 280
                        canvas.paste(
                            ImageOps.contain(Image.fromarray(np.asarray(frame[..., :3], dtype=np.uint8)), (256, 256)),
                            (x, y),
                        )
                        draw.text((x, y + 258), names.variant_names[ids[index]], fill="white")
                    canvas.save(args.output / f"retina_{step:04d}.png")
                    if "wrist_eye" in wrist_names:
                        wrist = raw_env.unwrapped.scene["wrist_eye"]
                        frames = wrist.data.output["rgb"].torch.cpu().numpy()
                        for index, frame in enumerate(frames):
                            x, y = (index % columns) * 256, (index // columns) * 280
                            canvas.paste(ImageOps.contain(Image.fromarray(frame), (256, 256)), (x, y))
                        canvas.save(args.output / f"wrist_{step:04d}.png")
                with torch.inference_mode():
                    torch.cuda.synchronize(env.device)
                    started = time.perf_counter()
                    actions = model(obs)
                    if not torch.isfinite(actions).all():
                        raise RuntimeError("Nonfinite policy actions")
                    obs, rewards, dones, _ = env.step(actions)
                    if "wrist_eye" in wrist_names:
                        robot = raw_env.unwrapped.scene["robot"]
                        wrist = raw_env.unwrapped.scene["wrist_eye"]
                        hand = robot.body_names.index("panda_hand")
                        position, orientation = combine_frame_transforms(
                            robot.data.body_pos_w[:, hand],
                            robot.data.body_quat_w[:, hand],
                            torch.tensor(wrist.cfg.offset.pos, device=env.device).expand(env.num_envs, -1),
                            torch.tensor(wrist.cfg.offset.rot, device=env.device).expand(env.num_envs, -1),
                        )
                        error = (wrist.data.pos_w.torch - position).abs().amax().item()
                        mount_error = max(mount_error, error)
                        if error > 1e-4 or not torch.allclose(
                            (wrist.data.quat_w_opengl.torch * orientation).sum(-1).abs(),
                            torch.ones(env.num_envs, device=env.device),
                            atol=1e-5,
                        ):
                            (args.output / "mount-error.json").write_text(
                                json.dumps(
                                    {
                                        "step": step,
                                        "position_error": error,
                                        "expected_position": position.cpu().tolist(),
                                        "actual_position": wrist.data.pos_w.torch.cpu().tolist(),
                                        "expected_orientation": orientation.cpu().tolist(),
                                        "actual_orientation": wrist.data.quat_w_opengl.torch.cpu().tolist(),
                                    },
                                    indent=2,
                                )
                            )
                            raise RuntimeError(f"Wrist camera no longer matches its rigid hand mount: {error} m")
                    if not args.state_only:
                        from isaaclab_tasks.contrib.nist.mdp.grasp import grasp_fixation_context

                        gate = grasp_fixation_context(raw_env.unwrapped)
                        fixation_trace.append(
                            {
                                "step": step,
                                "grasped": gate.grasped.cpu().tolist(),
                                "grasp_count": gate.grasp_count.cpu().tolist(),
                                "done": dones.bool().cpu().tolist(),
                            }
                        )
                    torch.cuda.synchronize(env.device)
                    if step >= min(10, args.steps // 2):
                        step_times.append(time.perf_counter() - started)
                    model.reset(dones)
                    reward_sum += rewards.sum().item()
                    resets += dones.sum().item()
            result = {
                "task": task,
                "steps": args.steps,
                "num_envs": args.num_envs,
                "resets": resets,
                "mean_step_reward": reward_sum / (args.steps * args.num_envs),
                "model": state_key,
                "mean_control_step_seconds": float(np.mean(step_times)),
                "render_mode": None if args.state_only else cfg.scene.eye.data_types[0],
                "max_wrist_mount_position_error_m": mount_error if "wrist_eye" in wrist_names else None,
            }
            (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
            if fixation_trace:
                (args.output / "fixation_trace.json").write_text(json.dumps(fixation_trace) + "\n")
            print(json.dumps(result))
        finally:
            env.close()


if __name__ == "__main__":
    main()
