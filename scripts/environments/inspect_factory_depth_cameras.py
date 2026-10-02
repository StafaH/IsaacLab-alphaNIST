# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Capture Factory camera RGB, raw depth, and student depth observations for inspection."""

from __future__ import annotations

import argparse

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

_CAMERAS = {
    "wrist_camera_1": "wrist_depth_1",
    "wrist_camera_2": "wrist_depth_2",
    "third_person_camera": "third_person_depth",
}
_VARIANTS = ("rod_insert_12mm", "rod_insert_16mm", "peg_insert_12mm", "peg_insert_16mm")
_POSITION_AXES = ("x", "y", "z")
_ORIENTATION_AXES = ("roll", "pitch", "yaw")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=7)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--state_table_size", type=int, default=1024)
parser.add_argument("--checkpoint", required=True, help="State-based RSL-RL teacher checkpoint.")
parser.add_argument("--capture_steps", type=int, nargs="+", default=[0, 20, 40, 80])
parser.add_argument("--samples_per_cell", type=int, default=3)
parser.add_argument("--randomization_scale", type=float, default=1.0)
parser.add_argument("--capture_instance_segmentation", action="store_true")
parser.add_argument(
    "--third_person_position",
    type=float,
    nargs=3,
    metavar=("X", "Y", "Z"),
    help="Override external camera position [m].",
)
parser.add_argument(
    "--third_person_quaternion",
    type=float,
    nargs=4,
    metavar=("W", "X", "Y", "Z"),
    help="Override external camera world-convention orientation (w, x, y, z).",
)
parser.add_argument("--third_person_focal_length", type=float, help="Override external camera focal length [mm].")
parser.add_argument(
    "--third_person_resolution",
    type=int,
    nargs=2,
    metavar=("WIDTH", "HEIGHT"),
    help="Override external camera render resolution.",
)
parser.add_argument("--state_bank_dir", help="Replay saved reset states from another camera diagnostic run.")
parser.add_argument(
    "--replay_trajectory", action="store_true", help="Render saved teacher states at capture steps without stepping."
)
parser.add_argument("--output_dir", default="logs/factory_camera_diagnostics")
add_launcher_args(parser)
args = parser.parse_args()

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS  # noqa: E402
from isaaclab_tasks.contrib.nist.factory_depth_env_cfg import FactoryDepthThirdPersonEnvCfg  # noqa: E402
from isaaclab_tasks.contrib.nist.mdp.depth import preprocess_factory_depth  # noqa: E402
from isaaclab_tasks.contrib.nist.utils import reset_state  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402


def _torch(value: torch.Tensor | object) -> torch.Tensor:
    return value if isinstance(value, torch.Tensor) else value.torch


def _scale_range(bounds: tuple[float, float], scale: float, *, noise: bool = False) -> tuple[float, float]:
    center = 0.0 if noise else (bounds[0] + bounds[1]) / 2.0
    return center + (bounds[0] - center) * scale, center + (bounds[1] - center) * scale


def _scale_pose_range(pose_range: dict[str, tuple[float, float]], scale: float, *, noise: bool = False) -> None:
    for axis in (*_POSITION_AXES, *_ORIENTATION_AXES):
        if axis in pose_range:
            pose_range[axis] = _scale_range(pose_range[axis], scale, noise=noise)


def _scale_reset_randomization(cfg: FactoryDepthThirdPersonEnvCfg, scale: float) -> None:
    """Scale fixed and held asset pose ranges in each applicable reset strategy."""
    reset_terms = cfg.events.reset_strategies.params["reset_term"].params["terms"]
    _scale_pose_range(reset_terms["reset_fixed_asset"].params["pose_range"], scale)
    strategies = reset_terms["reset_strategies"].params["terms"]
    _scale_pose_range(strategies["start_random"].params["terms"]["reset_held_asset"].params["pose_range"], scale)
    drop = strategies["start_pick"].params["terms"]["reset_held_asset"].params["drop_term"]
    _scale_pose_range(drop.params["pose_range"], scale)
    noise_cfg = strategies["start_near_assembled"].params["terms"]["reset_held_asset"].params["pose_noise"]
    for axis in (*_POSITION_AXES, *_ORIENTATION_AXES):
        setattr(noise_cfg, axis, _scale_range(getattr(noise_cfg, axis), scale, noise=True))
    for strategy_name in ("grasped_near_goal", "start_grasped", "start_near_grasped"):
        inhand_range = strategies[strategy_name].params["terms"]["reset_held_asset"].params["held_asset_inhand_range"]
        _scale_pose_range(inhand_range, scale, noise=True)


def _depth_image(depth: np.ndarray, mask: np.ndarray) -> Image.Image:
    clipped = np.clip(depth, 0.05, 2.0)
    gray = np.asarray(255 * (1.0 - (clipped - 0.05) / 1.95), dtype=np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    rgb[~mask] = (255, 0, 255)
    return Image.fromarray(rgb).resize((256, 256))


def _student_resolution_pixel_count(mask: np.ndarray, output_size: tuple[int, int]) -> int:
    """Count visible object pixels after the student's nearest-neighbor resize."""
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    resized = F.interpolate(tensor, size=output_size, mode="nearest")
    return int(resized.count_nonzero())


def _make_sheet(variant: str, strategy: str, step: int, images: dict[str, dict[str, np.ndarray]]) -> Image.Image:
    show_segmentation = "fixed_visible_mask" in next(iter(images.values()))
    sheet = Image.new("RGB", ((5 if show_segmentation else 4) * 256, len(_CAMERAS) * 290), "white")
    draw = ImageDraw.Draw(sheet)
    for row, camera_name in enumerate(_CAMERAS):
        data = images[camera_name]
        raw = data["raw_depth"]
        processed = data["processed"]
        valid = data["mask"]
        panels = (
            Image.fromarray(data["rgb"][..., :3]).resize((256, 256)),
            _depth_image(raw, np.isfinite(raw) & (raw >= 0.05) & (raw <= 2.0)),
            _depth_image(processed * 2.0, valid),
            Image.fromarray((valid.astype(np.uint8) * 255), mode="L").convert("RGB").resize((256, 256)),
        )
        labels = ("RGB", "Raw depth [m]", "Student depth", "Valid mask")
        if show_segmentation:
            segmentation = np.zeros((*raw.shape, 3), dtype=np.uint8)
            segmentation[data["fixed_visible_mask"]] = (255, 64, 64)
            segmentation[data["held_visible_mask"]] = (64, 128, 255)
            panels += (Image.fromarray(segmentation).resize((256, 256)),)
            labels += ("Fixed: red; held: blue",)
        for column, (label, panel) in enumerate(zip(labels, panels)):
            sheet.paste(panel, (column * 256, row * 290 + 32))
            draw.text((column * 256, row * 290 + 17), label, fill="black")
        draw.text((0, row * 290 + 2), f"{variant} {strategy} step={step} {camera_name}", fill="black")
    return sheet


def _capture(
    env: ManagerBasedRLEnv,
    obs: dict,
    strategies: list[str | None],
    step: int,
    sample_index: int,
    randomization_scale: float,
    active: torch.Tensor,
    output_dir: Path,
) -> list[dict]:
    variant_ids = _torch(env.scene["fixed_asset"].mesh_variant_ids).cpu().tolist()
    variants = [ASSEMBLY_VARIANTS[int(index)].name for index in variant_ids]
    fixed_poses = _torch(env.scene["fixed_asset"].data.root_pose_w).detach().cpu().numpy()
    held_poses = _torch(env.scene["held_asset"].data.root_pose_w).detach().cpu().numpy()
    images_by_env: dict[int, dict[str, dict[str, np.ndarray]]] = defaultdict(dict)
    rows = []

    for camera_name, group_name in _CAMERAS.items():
        camera = env.scene.sensors[camera_name]
        raw = _torch(camera.data.output["depth"]).detach()
        rgb = _torch(camera.data.output["rgb"]).detach()
        student = obs[group_name]
        expected = preprocess_factory_depth(raw)
        if raw.shape[0] != env.num_envs or rgb.shape[0] != env.num_envs or student.shape != expected.shape:
            raise ValueError(
                f"Unexpected camera or student shape for {camera_name}: {raw.shape}, {rgb.shape}, {student.shape}"
            )
        difference = (student - expected).abs().amax(dim=(1, 2, 3)).cpu().numpy()
        raw_np = raw[..., 0].cpu().numpy()
        rgb_np = rgb.cpu().numpy()
        student_np = student.cpu().numpy()
        camera_positions = _torch(camera.data.pos_w).detach().cpu().numpy()
        camera_orientations = _torch(camera.data.quat_w_world).detach().cpu().numpy()
        camera_intrinsics = _torch(camera.data.intrinsic_matrices).detach().cpu().numpy()
        if args.capture_instance_segmentation:
            segmentation_np = _torch(camera.data.output["instance_segmentation"]).detach().cpu().numpy()[..., 0]
            label_to_id = {
                label: instance_id
                for instance_id, label in camera.data.info["instance_segmentation"]["idToLabels"].items()
            }

        for env_index, variant in enumerate(variants):
            if not bool(active[env_index]) or strategies[env_index] is None:
                continue
            depth = raw_np[env_index]
            valid_raw = np.isfinite(depth) & (depth >= 0.05) & (depth <= 2.0)
            valid_values = depth[valid_raw]
            mask = student_np[env_index, ..., 1] > 0.5
            if args.capture_instance_segmentation:
                fixed_id = label_to_id[f"/World/envs/env_{env_index}/FixedAsset"]
                held_id = label_to_id[f"/World/envs/env_{env_index}/HeldAsset"]
                fixed_visible_mask = segmentation_np[env_index] == fixed_id
                held_visible_mask = segmentation_np[env_index] == held_id
            row = {
                "reset_strategy": strategies[env_index],
                "randomization_scale": randomization_scale,
                "sample_index": sample_index,
                "episode_step": step,
                "env": env_index,
                "variant": variant,
                "camera": camera_name,
                "raw_valid_fraction": float(valid_raw.mean()),
                "processed_valid_fraction": float(mask.mean()),
                "nonfinite_fraction": float((~np.isfinite(depth)).mean()),
                "zero_fraction": float((depth == 0.0).mean()),
                "too_near_fraction": float((np.isfinite(depth) & (depth < 0.05)).mean()),
                "too_far_fraction": float((np.isfinite(depth) & (depth > 2.0)).mean()),
                "center_valid_fraction": float(mask[32:96, 32:96].mean()),
                "valid_depth_p05_m": float(np.percentile(valid_values, 5)) if valid_values.size else None,
                "valid_depth_median_m": float(np.median(valid_values)) if valid_values.size else None,
                "valid_depth_p95_m": float(np.percentile(valid_values, 95)) if valid_values.size else None,
                "student_max_abs_error": float(difference[env_index]),
                "rgb_std": float(rgb_np[env_index, ..., :3].std()),
            }
            if args.capture_instance_segmentation:
                row["fixed_visible_pixels"] = int(fixed_visible_mask.sum())
                row["held_visible_pixels"] = int(held_visible_mask.sum())
                row["fixed_visible_pixels_student"] = _student_resolution_pixel_count(
                    fixed_visible_mask, student_np.shape[1:3]
                )
                row["held_visible_pixels_student"] = _student_resolution_pixel_count(
                    held_visible_mask, student_np.shape[1:3]
                )
            rows.append(row)
            images_by_env[env_index][camera_name] = {
                "raw_depth": depth,
                "rgb": rgb_np[env_index],
                "processed": student_np[env_index, ..., 0],
                "mask": mask,
                "fixed_pose_w": fixed_poses[env_index],
                "held_pose_w": held_poses[env_index],
                "camera_position_w": camera_positions[env_index],
                "camera_quat_w_world": camera_orientations[env_index],
                "camera_intrinsic_matrix": camera_intrinsics[env_index],
            }
            if args.capture_instance_segmentation:
                images_by_env[env_index][camera_name]["fixed_visible_mask"] = fixed_visible_mask
                images_by_env[env_index][camera_name]["held_visible_mask"] = held_visible_mask

    for env_index, images in images_by_env.items():
        variant = variants[env_index]
        strategy = strategies[env_index]
        if len(images) != len(_CAMERAS) or strategy is None:
            continue
        prefix = output_dir / f"{strategy}_{variant}_sample{sample_index:02d}_step{step:03d}"
        _make_sheet(variant, strategy, step, images).save(prefix.with_suffix(".png"))
        np.savez_compressed(
            prefix.with_suffix(".npz"),
            **{f"{name}_{field}": array for name, data in images.items() for field, array in data.items()},
        )
    return rows


def _place_reset_states(
    env: ManagerBasedRLEnv, variant_index: int, sample_index: int, output_dir: Path, bank_dir: Path | None
) -> tuple[dict, list[str | None], torch.Tensor]:
    """Start one environment per reset strategy from validated accumulator states."""
    env.reset()
    accumulator = env.event_manager.get_term_cfg("reset_strategies").func
    strategies = list(accumulator.state_tag_names)
    if env.num_envs < len(strategies):
        raise ValueError(f"Need at least {len(strategies)} environments for all reset strategies.")
    slots: list[int] = []
    bank_file = f"{_VARIANTS[variant_index]}_sample{sample_index:02d}_states.pt"
    bank = torch.load(bank_dir / bank_file, map_location="cpu", weights_only=True) if bank_dir is not None else None
    labels: list[str | None] = [None] * env.num_envs if bank is None else bank["labels"]
    if (
        len(labels) != env.num_envs
        or any(
            label is not None and label != strategies[index] for index, label in enumerate(labels[: len(strategies)])
        )
        or any(label is not None for label in labels[len(strategies) :])
    ):
        raise ValueError(f"Reset state bank entry {bank_file} does not match this task configuration.")
    for strategy_index, strategy in enumerate(strategies):
        if bank is not None and labels[strategy_index] is None:
            continue
        cell = strategy_index * len(accumulator.variant_names) + variant_index
        matching = (accumulator.state_cell_indices == cell).nonzero(as_tuple=True)[0]
        if matching.numel() == 0 or (bank is None and matching.numel() <= sample_index):
            if bank is not None:
                raise ValueError(f"No validated reset slot for {strategy}/{accumulator.variant_names[variant_index]}.")
            print(
                f"[WARN] Missing reset sample {sample_index} for {strategy}/{accumulator.variant_names[variant_index]}"
            )
            continue
        slots.append(int(matching[min(sample_index, matching.numel() - 1)]))
        labels[strategy_index] = strategy
    env_ids = torch.tensor(
        [i for i, label in enumerate(labels) if label is not None], device=env.device, dtype=torch.long
    )
    if env_ids.numel():
        slot_ids = torch.tensor(slots, device=env.device, dtype=torch.long)
        state_data = accumulator.state_data[slot_ids]
        if bank is not None:
            if bank["states"].shape != state_data.shape:
                raise ValueError(f"Reset state bank entry {bank_file} does not match this task configuration.")
            state_data = bank["states"].to(env.device)
        else:
            torch.save({"states": state_data.cpu(), "labels": labels}, output_dir / bank_file)
        reset_state.set_reset_state(env, state_data, env_ids, accumulator.reset_assets, is_relative=True)
        accumulator.sampled_slots[env_ids] = slot_ids
        accumulator.sampled_cells[env_ids] = accumulator.state_cell_indices[slot_ids]
        _render_restored_state(env, env_ids)
    else:
        env.obs_buf = env.observation_manager.compute(update_history=True)
    active = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    active[env_ids] = True
    return env.obs_buf, labels, active


def _render_restored_state(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> dict:
    """Refresh simulation frames and observations after restoring physical state."""
    env.scene.write_data_to_sim()
    env.sim.forward()
    for sensor in env.scene.sensors.values():
        sensor.reset(env_ids)
    for _ in range(max(1, env.cfg.num_rerenders_on_reset)):
        env.sim.render()
    env.observation_manager.reset(env_ids)
    env.obs_buf = env.observation_manager.compute(update_history=True)
    return env.obs_buf


def _trajectory_file(directory: Path, variant: str, sample_index: int, step: int) -> Path:
    return directory / f"{variant}_sample{sample_index:02d}_step{step:03d}_states.pt"


def _capture_sample_trajectory(
    env: ManagerBasedRLEnv,
    wrapped: RslRlVecEnvWrapper,
    policy,
    obs: dict,
    strategies: list[str | None],
    active: torch.Tensor,
    variant: str,
    sample_index: int,
    capture_steps: list[int],
    output_dir: Path,
    bank_dir: Path | None,
) -> list[dict]:
    """Capture a teacher rollout or render saved trajectory states from another view."""
    accumulator = env.event_manager.get_term_cfg("reset_strategies").func
    rows: list[dict] = []
    if args.replay_trajectory:
        for step in capture_steps:
            snapshot = torch.load(
                _trajectory_file(bank_dir, variant, sample_index, step), map_location="cpu", weights_only=True
            )
            if snapshot["labels"] != strategies or snapshot["active"].shape != active.shape:
                raise ValueError(f"Trajectory snapshot does not match {variant} sample {sample_index}.")
            active = snapshot["active"].to(env.device)
            env_ids = active.nonzero(as_tuple=True)[0]
            if snapshot["states"].shape != (len(env_ids), accumulator.state_data.shape[1]):
                raise ValueError(f"Trajectory state shape does not match {variant} sample {sample_index}.")
            if not len(env_ids):
                continue
            reset_state.set_reset_state(
                env, snapshot["states"].to(env.device), env_ids, accumulator.reset_assets, is_relative=True
            )
            obs = _render_restored_state(env, env_ids)
            rows.extend(
                _capture(env, obs, strategies, step, sample_index, args.randomization_scale, active, output_dir)
            )
        return rows

    for step in range(capture_steps[-1] + 1):
        if step in capture_steps:
            env_ids = active.nonzero(as_tuple=True)[0]
            torch.save(
                {
                    "states": reset_state.get_reset_state(
                        env, env_ids, accumulator.reset_assets, is_relative=True
                    ).cpu(),
                    "active": active.cpu(),
                    "labels": strategies,
                },
                _trajectory_file(output_dir, variant, sample_index, step),
            )
            rows.extend(
                _capture(env, obs, strategies, step, sample_index, args.randomization_scale, active, output_dir)
            )
        if step == capture_steps[-1] or not bool(active.any()):
            break
        actions = policy(wrapped.get_observations())
        obs, _, terminated, truncated, _ = env.step(actions)
        active &= ~(terminated | truncated)
    # Record empty later steps so replay can distinguish completed episodes from missing snapshots.
    for future_step in capture_steps:
        if future_step > step:
            torch.save(
                {
                    "states": accumulator.state_data.new_empty((0, accumulator.state_data.shape[1])).cpu(),
                    "active": active.cpu(),
                    "labels": strategies,
                },
                _trajectory_file(output_dir, variant, sample_index, future_step),
            )
    return rows


def main() -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bank_dir = Path(args.state_bank_dir).resolve() if args.state_bank_dir else None
    if args.replay_trajectory and bank_dir is None:
        raise ValueError("replay_trajectory requires state_bank_dir.")
    if bank_dir is not None:
        if bank_dir == output_dir:
            raise ValueError("state_bank_dir and output_dir must be different directories.")
        bank_config = json.loads((bank_dir / "run_config.json").read_text())
        requested = {
            "randomization_scale": args.randomization_scale,
            "samples_per_cell": args.samples_per_cell,
            "variants": list(_VARIANTS),
            "seed": args.seed,
        }
        for field, value in requested.items():
            if bank_config[field] != value:
                raise ValueError(f"Reset state bank {field}={bank_config[field]!r} does not match {value!r}.")
        if args.replay_trajectory and not set(args.capture_steps).issubset(bank_config["capture_steps"]):
            raise ValueError("The reset state bank does not contain all requested trajectory steps.")
    sys.argv = [sys.argv[0]]
    if min(args.capture_steps) < 0:
        raise ValueError("capture_steps must be nonnegative.")
    if args.samples_per_cell < 1:
        raise ValueError("samples_per_cell must be positive.")
    if not 0.0 <= args.randomization_scale <= 1.0:
        raise ValueError("randomization_scale must be between 0 and 1.")
    capture_steps = sorted(set(args.capture_steps))
    cfg, _ = resolve_task_config(
        "IsaacContrib-Factory-Variant-Depth-ThirdPerson-Franka", "rsl_rl_distillation_cfg_entry_point"
    )
    _, teacher_cfg = resolve_task_config("IsaacContrib-Factory-Variant-Franka", "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.sim.physics.solver_cfg.separate_worlds = True
    cfg.events.assembly_variants.params["variant_names"] = _VARIANTS
    cfg.events.reset_strategies.params["state_table_size"] = args.state_table_size
    cfg.actions.gripper_action.control_hz = 1.0
    _scale_reset_randomization(cfg, args.randomization_scale)
    external_camera = cfg.scene.third_person_camera
    if args.third_person_position is not None:
        external_camera.offset.pos = tuple(args.third_person_position)
    if args.third_person_quaternion is not None:
        external_camera.offset.rot = tuple(args.third_person_quaternion)
    if args.third_person_focal_length is not None:
        external_camera.spawn.focal_length = args.third_person_focal_length
    if args.third_person_resolution is not None:
        external_camera.width, external_camera.height = args.third_person_resolution
    if args.capture_instance_segmentation:
        cfg.scene.fixed_asset.spawn.semantic_tags = [("class", "fixed_asset")]
        cfg.scene.held_asset.spawn.semantic_tags = [("class", "held_asset")]
    for camera_name in _CAMERAS:
        camera_cfg = getattr(cfg.scene, camera_name)
        camera_cfg.data_types = ["depth", "rgb"]
        if args.capture_instance_segmentation:
            camera_cfg.data_types.append("instance_segmentation")
            camera_cfg.renderer_cfg.colorize_instance_segmentation = False
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "randomization_scale": args.randomization_scale,
                "samples_per_cell": args.samples_per_cell,
                "capture_steps": capture_steps,
                "capture_instance_segmentation": args.capture_instance_segmentation,
                "variants": _VARIANTS,
                "checkpoint": args.checkpoint,
                "seed": cfg.seed,
                "third_person_position": external_camera.offset.pos,
                "third_person_quaternion": external_camera.offset.rot,
                "third_person_focal_length": external_camera.spawn.focal_length,
                "third_person_resolution": [external_camera.width, external_camera.height],
                "state_bank_dir": str(bank_dir) if bank_dir is not None else None,
                "replay_trajectory": args.replay_trajectory,
            },
            indent=2,
        )
        + "\n"
    )

    rows: list[dict] = []
    with launch_simulation(cfg, args):
        env = ManagerBasedRLEnv(cfg=cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=teacher_cfg.clip_actions)
            runner = OnPolicyRunner(wrapped, teacher_cfg.to_dict(), log_dir=None, device=teacher_cfg.device)
            runner.load(str(Path(args.checkpoint).resolve()))
            policy = runner.get_inference_policy(device=env.device)
            print(f"[INFO] Reset labels: {env.event_manager.get_term_cfg('reset_strategies').func.state_tag_names}")
            with torch.inference_mode():
                for variant_index, variant in enumerate(_VARIANTS):
                    for sample_index in range(args.samples_per_cell):
                        obs, strategies, active = _place_reset_states(
                            env, variant_index, sample_index, output_dir, bank_dir
                        )
                        print(
                            f"[INFO] Capturing {variant} sample {sample_index}:"
                            f" {sum(label is not None for label in strategies)} reset modes"
                        )
                        rows.extend(
                            _capture_sample_trajectory(
                                env,
                                wrapped,
                                policy,
                                obs,
                                strategies,
                                active,
                                variant,
                                sample_index,
                                capture_steps,
                                output_dir,
                                bank_dir,
                            )
                        )
        finally:
            env.close()

    if not rows:
        raise RuntimeError("No reset states or camera frames were captured.")
    with (output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for camera_name in _CAMERAS:
        for strategy in sorted({row["reset_strategy"] for row in rows}):
            for step in capture_steps:
                subset = [
                    row
                    for row in rows
                    if row["camera"] == camera_name
                    and row["reset_strategy"] == strategy
                    and row["episode_step"] == step
                ]
                if not subset:
                    continue
                summary[f"{camera_name}/{strategy}/step_{step}"] = {
                    "frames": len(subset),
                    "mean_raw_valid_fraction": float(np.mean([row["raw_valid_fraction"] for row in subset])),
                    "mean_processed_valid_fraction": float(
                        np.mean([row["processed_valid_fraction"] for row in subset])
                    ),
                    "mean_zero_fraction": float(np.mean([row["zero_fraction"] for row in subset])),
                    "mean_center_valid_fraction": float(np.mean([row["center_valid_fraction"] for row in subset])),
                    "max_student_error": max(row["student_max_abs_error"] for row in subset),
                }
                if args.capture_instance_segmentation:
                    for asset in ("fixed", "held"):
                        raw_pixels = [row[f"{asset}_visible_pixels"] for row in subset]
                        student_pixels = [row[f"{asset}_visible_pixels_student"] for row in subset]
                        summary[f"{camera_name}/{strategy}/step_{step}"].update(
                            {
                                f"median_{asset}_visible_pixels": int(np.median(raw_pixels)),
                                f"{asset}_visible_fraction": float(np.mean(np.asarray(raw_pixels) > 0)),
                                f"median_{asset}_visible_pixels_student": int(np.median(student_pixels)),
                                f"{asset}_visible_fraction_student": float(np.mean(np.asarray(student_pixels) > 0)),
                            }
                        )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Camera diagnostics saved to {output_dir}")


if __name__ == "__main__":
    main()
