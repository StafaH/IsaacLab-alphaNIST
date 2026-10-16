# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare Factory depth policies and action baselines on the same validated reset states."""

from __future__ import annotations

import argparse

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

_VARIANTS = ("rod_insert_12mm", "rod_insert_16mm", "peg_insert_12mm", "peg_insert_16mm")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--teacher_checkpoint", required=True)
parser.add_argument(
    "--student_checkpoint",
    action="append",
    default=[],
    help="Student checkpoint as MODE=PATH; MODE is depth, state_depth, state_only, or full_oracle. "
    "A bare path uses the legacy mode flags. Repeat to compare policies on identical starts.",
)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seed", type=int, default=0, help="Seed for generating the paired reset-state bank.")
parser.add_argument("--state_table_size", type=int, default=2048)
parser.add_argument("--state_bank_dir", help="Reuse the saved reset states and run configuration in this directory.")
parser.add_argument("--samples_per_variant", type=int, default=8)
parser.add_argument(
    "--variant", action="append", choices=_VARIANTS, help="Assembly variant to evaluate; repeat as needed."
)
parser.add_argument("--reset_strategy", action="append", help="Reset strategy to evaluate; repeat to compare several.")
parser.add_argument("--randomization_scale", type=float, default=0.01)
parser.add_argument("--max_steps", type=int, default=None)
parser.add_argument("--hybrid_actions", action="store_true", help="Evaluate teacher/student arm-gripper action mixes.")
parser.add_argument("--no_baselines", action="store_true", help="Skip zero-action and closed-gripper baselines.")
parser.add_argument("--teacher_only", action="store_true", help="Evaluate only the teacher policy.")
parser.add_argument("--capture_visibility", action="store_true", help="Count asset pixels in the student wrist views.")
parser.add_argument(
    "--trace_visibility", action="store_true", help="Trace target pixels with valid depth for the selected episode."
)
parser.add_argument(
    "--visibility_trace_samples",
    type=int,
    default=1,
    help="Trace this many samples of --video_variant, starting from sample index 0.",
)
parser.add_argument(
    "--trace_counterfactual_actions",
    action="store_true",
    help="Evaluate the depth student on teacher-visited observations without applying its actions.",
)
parser.add_argument(
    "--camera_search", action="store_true", help="Replay captured scenes to screen external camera views."
)
parser.add_argument(
    "--mirror_baseline",
    action="store_true",
    help="Show both wrists and baseline/mirrored external views in camera replay.",
)
parser.add_argument("--camera_comparison_dir", help="Render selected-view videos from an existing camera-search run.")
parser.add_argument("--save_scene_snapshots", action="store_true", help="Save full physical scenes for camera replay.")
parser.add_argument("--snapshot_interval", type=int, default=25, help="Capture every N control steps, before actions.")
parser.add_argument("--camera_search_rounds", type=int, choices=(1, 2, 3), default=3)
parser.add_argument("--trace_peg", action="store_true", help="Save action/pose traces and sampled RGB/depth peg views.")
parser.add_argument("--third_person", action="store_true", help="Use the depth task with an external camera.")
parser.add_argument(
    "--record_videos", action="store_true", help="Record one synchronized three-camera video per policy and reset type."
)
parser.add_argument("--video_variant", choices=_VARIANTS, default="peg_insert_12mm")
parser.add_argument("--video_sample_index", type=int, default=0)
parser.add_argument("--video_fps", type=int, default=25)
parser.add_argument("--focused_insertion", action="store_true", help="Collect only grasped-near-goal reset states.")
parser.add_argument("--image_resolution", type=int, default=128, help="Square student depth image size in pixels.")
parser.add_argument("--policy_oracle", action="store_true", help="Also give the student the teacher policy state.")
parser.add_argument("--full_oracle", action="store_true", help="Give the student the teacher's state and point cloud.")
parser.add_argument("--output_dir", default="logs/factory_depth_paired_eval")
add_launcher_args(parser)
args = parser.parse_args()

import copy  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.contrib.nist.utils import reset_state  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402


def _scale_pose_range(pose_range: dict[str, tuple[float, float]], scale: float, *, noise: bool = False) -> None:
    for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
        if axis in pose_range:
            low, high = pose_range[axis]
            center = 0.0 if noise else (low + high) / 2.0
            pose_range[axis] = center + (low - center) * scale, center + (high - center) * scale


def _scale_reset_randomization(cfg, scale: float) -> None:
    """Scale the same four pose-randomization groups as the camera diagnostic."""
    reset_terms = cfg.events.reset_strategies.params["reset_term"].params["terms"]
    _scale_pose_range(reset_terms["reset_fixed_asset"].params["pose_range"], scale)
    strategies = reset_terms["reset_strategies"].params["terms"]
    if "start_random" in strategies:
        _scale_pose_range(strategies["start_random"].params["terms"]["reset_held_asset"].params["pose_range"], scale)
    if "start_pick" in strategies:
        drop = strategies["start_pick"].params["terms"]["reset_held_asset"].params["drop_term"]
        _scale_pose_range(drop.params["pose_range"], scale)
    if "start_near_assembled" in strategies:
        noise_cfg = strategies["start_near_assembled"].params["terms"]["reset_held_asset"].params["pose_noise"]
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            low, high = getattr(noise_cfg, axis)
            setattr(noise_cfg, axis, (low * scale, high * scale))
    for name in ("grasped_near_goal", "start_grasped", "start_near_grasped"):
        if name in strategies:
            inhand_range = strategies[name].params["terms"]["reset_held_asset"].params["held_asset_inhand_range"]
            _scale_pose_range(inhand_range, scale, noise=True)


def _select_states(env: ManagerBasedRLEnv, reset_strategy: str) -> tuple[torch.Tensor, list[dict]]:
    env.reset()
    accumulator = env.event_manager.get_term_cfg("reset_strategies").func
    if reset_strategy not in accumulator.state_tag_names:
        raise ValueError(f"Unknown reset strategy {reset_strategy!r}: {accumulator.state_tag_names}")
    strategy_index = accumulator.state_tag_names.index(reset_strategy)
    slot_ids = []
    labels = []
    for variant in args.variant or _VARIANTS:
        variant_index = accumulator.variant_names.index(variant)
        cell = strategy_index * len(accumulator.variant_names) + variant_index
        matching = (accumulator.state_cell_indices == cell).nonzero(as_tuple=True)[0]
        if matching.numel() < args.samples_per_variant:
            raise RuntimeError(f"Only {matching.numel()} validated starts for {variant}/{reset_strategy}.")
        for sample_index, slot in enumerate(matching[: args.samples_per_variant].tolist()):
            slot_ids.append(slot)
            labels.append(
                {"reset_strategy": reset_strategy, "variant": variant, "sample_index": sample_index, "reset_slot": slot}
            )
    return accumulator.state_data[slot_ids].clone(), labels


def _load_states(env: ManagerBasedRLEnv, reset_strategy: str, bank_dir: Path) -> tuple[torch.Tensor, list[dict]]:
    """Load a reset bank after verifying strategy, variant, and sample labels."""
    expected_states, expected_labels = _select_states(env, reset_strategy)
    bank = torch.load(bank_dir / f"{reset_strategy}_states.pt", map_location="cpu", weights_only=True)
    states, labels = bank["states"], bank["labels"]
    label_keys = ("reset_strategy", "variant", "sample_index")
    labels_match = len(labels) == len(expected_labels) and all(
        tuple(label[key] for key in label_keys) == tuple(expected[key] for key in label_keys)
        for label, expected in zip(labels, expected_labels)
    )
    if not labels_match or states.shape != expected_states.shape:
        raise ValueError(f"Reset bank for {reset_strategy} does not match the current task configuration.")
    return states.to(env.device), expected_labels


def _restore_states(env: ManagerBasedRLEnv, states: torch.Tensor, labels: list[dict]) -> None:
    env.reset()
    count = len(labels)
    env_ids = torch.arange(count, device=env.device)
    accumulator = env.event_manager.get_term_cfg("reset_strategies").func
    reset_state.set_reset_state(env, states, env_ids, accumulator.reset_assets, is_relative=True)
    accumulator.sampled_slots[env_ids] = torch.tensor([row["reset_slot"] for row in labels], device=env.device)
    accumulator.sampled_cells[env_ids] = accumulator.state_cell_indices[accumulator.sampled_slots[env_ids]]
    env.scene.write_data_to_sim()
    env.sim.forward()
    # Reset invalidates sensor frames from env.reset(), which were rendered before restoring the saved state.
    for sensor in env.scene.sensors.values():
        sensor.reset(env_ids)
    for _ in range(max(1, env.cfg.num_rerenders_on_reset)):
        env.sim.render()
    env.observation_manager.reset(env_ids)
    env.obs_buf = env.observation_manager.compute(update_history=True)


def _visibility_counts(env: ManagerBasedRLEnv, count: int) -> list[dict[str, int | None]]:
    counts = [{} for _ in range(count)]
    camera_names = (
        ("wrist_camera_1", "wrist_camera_2", "third_person_camera")
        if args.third_person
        else ("wrist_camera_1", "wrist_camera_2")
    )
    for camera_name in camera_names:
        camera = env.scene.sensors[camera_name]
        segmentation = camera.data.output["instance_segmentation"]
        if not isinstance(segmentation, torch.Tensor):
            segmentation = segmentation.torch
        segmentation = segmentation[:count, ..., 0]
        label_to_id = {
            label: int(instance_id)
            for instance_id, label in camera.data.info["instance_segmentation"]["idToLabels"].items()
        }
        for asset_name in ("FixedAsset", "HeldAsset"):
            for env_index in range(count):
                instance_id = label_to_id.get(f"/World/envs/env_{env_index}/{asset_name}")
                if instance_id is None:
                    counts[env_index][f"{camera_name}_{asset_name.lower()}_pixels_128"] = None
                    continue
                mask = (segmentation[env_index] == instance_id).float()[None, None]
                mask = F.interpolate(mask, size=(128, 128), mode="nearest")
                counts[env_index][f"{camera_name}_{asset_name.lower()}_pixels_128"] = int(mask.sum())
    return counts


def _target_instance_ids(env: ManagerBasedRLEnv, env_index: int) -> dict[str, dict[str, int | None]]:
    """Resolve the selected environment's fixed and held asset instance IDs per camera."""
    camera_names = (
        ("wrist_camera_1", "wrist_camera_2", "third_person_camera")
        if args.third_person
        else ("wrist_camera_1", "wrist_camera_2")
    )
    target_ids = {}
    for camera_name in camera_names:
        labels = env.scene.sensors[camera_name].data.info["instance_segmentation"]["idToLabels"]
        label_to_id = {label: int(instance_id) for instance_id, label in labels.items()}
        target_ids[camera_name] = {
            asset_name: label_to_id.get(f"/World/envs/env_{env_index}/{asset_name.title()}Asset")
            for asset_name in ("fixed", "held")
        }
    return target_ids


def _target_depth_visibility(env: ManagerBasedRLEnv, env_index: int, target_ids: dict) -> dict[str, int | None]:
    """Count visible asset pixels and those with valid student depth at 128x128."""
    counts = {}
    for camera_name, asset_ids in target_ids.items():
        camera = env.scene.sensors[camera_name]
        segmentation = camera.data.output["instance_segmentation"]
        depth = camera.data.output["depth"]
        if not isinstance(segmentation, torch.Tensor):
            segmentation = segmentation.torch
        if not isinstance(depth, torch.Tensor):
            depth = depth.torch
        segmentation = F.interpolate(
            segmentation[env_index : env_index + 1, ..., 0][:, None].float(),
            size=(128, 128),
            mode="nearest",
        )[0, 0].to(torch.int64)
        valid_depth = torch.isfinite(depth[env_index, ..., 0])
        valid_depth &= depth[env_index, ..., 0] >= 0.05
        valid_depth &= depth[env_index, ..., 0] <= 2.0
        valid_depth = F.interpolate(valid_depth[None, None].float(), size=(128, 128), mode="nearest")[0, 0] > 0.5
        for asset_name, instance_id in asset_ids.items():
            prefix = f"{camera_name}_{asset_name}asset"
            if instance_id is None:
                counts[f"{prefix}_pixels_128"] = None
                counts[f"{prefix}_valid_depth_pixels_128"] = None
                continue
            asset_mask = segmentation == instance_id
            counts[f"{prefix}_pixels_128"] = int(asset_mask.sum())
            counts[f"{prefix}_valid_depth_pixels_128"] = int((asset_mask & valid_depth).sum())
    return counts


def _prepare_visibility_trace(env: ManagerBasedRLEnv, labels: list[dict]) -> dict | None:
    if not args.trace_visibility:
        return None
    selected_envs = {
        index: _target_instance_ids(env, index)
        for index, label in enumerate(labels)
        if label["variant"] == args.video_variant and label["sample_index"] < args.visibility_trace_samples
    }
    if len(selected_envs) != args.visibility_trace_samples:
        raise ValueError(
            f"Requested {args.visibility_trace_samples} visibility traces for {args.video_variant}, "
            f"found {len(selected_envs)} paired states."
        )
    return selected_envs


def _append_visibility_trace(
    traces: dict[int, list[dict]],
    env,
    active,
    labels,
    controller,
    step,
    progress,
    lift_m,
    actions,
    counterfactual_actions,
    target_ids,
) -> None:
    if target_ids is None:
        return
    robot = env.scene["robot"]
    body_index = robot.data.body_names.index("panda_hand")
    tensors = {
        "hand_pos": robot.data.body_pos_w,
        "hand_quat": robot.data.body_quat_w,
        "held_pos": env.scene["held_asset"].data.root_pos_w,
        "held_quat": env.scene["held_asset"].data.root_quat_w,
        "actions": actions,
    }
    tensors = {key: value if isinstance(value, torch.Tensor) else value.torch for key, value in tensors.items()}
    for env_index, camera_target_ids in target_ids.items():
        if not bool(active[env_index]):
            continue
        row = {
            **labels[env_index],
            "controller": controller,
            "step": step,
            "xy_error_m": float(progress.xy_distance[env_index]),
            "orientation_error_rad": float(progress.euler_xy_diff[env_index]),
            "z_error_m": float(progress.z_distance[env_index]),
            "held_lift_from_start_m": float(lift_m[env_index]),
            **_target_depth_visibility(env, env_index, camera_target_ids),
        }
        for prefix, values, slot in (
            ("hand_pos", tensors["hand_pos"], body_index),
            ("hand_quat_wxyz", tensors["hand_quat"], body_index),
            ("held_pos", tensors["held_pos"], None),
            ("held_quat_wxyz", tensors["held_quat"], None),
            ("action", tensors["actions"], None),
        ):
            vector = values[env_index] if slot is None else values[env_index, slot]
            suffixes = ("x", "y", "z") if "pos" in prefix else ("w", "x", "y", "z") if "quat" in prefix else None
            for index, value in enumerate(vector.detach().cpu().tolist()):
                suffix = f"_{suffixes[index]}" if suffixes is not None else f"_{index}"
                row[f"{prefix}{suffix}"] = float(value)
        if counterfactual_actions is not None:
            cf_actions = counterfactual_actions[env_index].detach().cpu().tolist()
            row.update({f"counterfactual_student_action_{i}": float(value) for i, value in enumerate(cf_actions)})
        traces[env_index].append(row)


def _save_visibility_traces(output_dir: Path, name: str, labels: list[dict], traces: dict[int, list[dict]]) -> None:
    for env_index, visibility_trace in traces.items():
        if not visibility_trace:
            continue
        visibility_path = (
            output_dir / f"visibility_{labels[env_index]['reset_strategy']}_{name}_{args.video_variant}_"
            f"{labels[env_index]['sample_index']}.csv"
        )
        with visibility_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(visibility_trace[0]))
            writer.writeheader()
            writer.writerows(visibility_trace)
        print(f"[VISIBILITY] Saved {visibility_path}", flush=True)


def _save_peg_views(env, observations, name: str, label: dict, env_index: int, step: int) -> None:
    """Save RGB, raw depth, and student depth for a selected peg episode."""
    root = Path(args.output_dir).resolve() / "peg_frames" / name / f"{label['variant']}_{label['sample_index']}"
    root.mkdir(parents=True, exist_ok=True)
    cameras = (("wrist_camera_1", "wrist_depth_1"), ("wrist_camera_2", "wrist_depth_2"))
    if args.third_person:
        cameras += (("third_person_camera", "third_person_depth"),)
    for camera_name, group_name in cameras:
        output = env.scene.sensors[camera_name].data.output
        raw = output["depth"]
        rgb = output["rgb"]
        raw = raw if isinstance(raw, torch.Tensor) else raw.torch
        rgb = rgb if isinstance(rgb, torch.Tensor) else rgb.torch
        depth = raw[env_index, ..., 0].detach().cpu().numpy()
        color = rgb[env_index, ..., :3].detach().cpu().numpy()
        student = observations[group_name][env_index].detach().cpu().numpy()
        np.savez_compressed(root / f"step_{step:03d}_{camera_name}.npz", depth=depth, rgb=color, student=student)
        depth_gray = (255 * (1 - np.clip(depth, 0.05, 2.0) / 2.0)).astype(np.uint8)
        depth_color = np.repeat(depth_gray[..., None], 3, axis=-1)
        depth_color[~np.isfinite(depth)] = (255, 0, 255)
        sheet = Image.new("RGB", (768, 256))
        sheet.paste(Image.fromarray(color).resize((256, 256)), (0, 0))
        sheet.paste(Image.fromarray(depth_color).resize((256, 256)), (256, 0))
        student_gray = (255 * student[..., 0]).clip(0, 255).astype(np.uint8)
        sheet.paste(Image.fromarray(student_gray).convert("RGB").resize((256, 256)), (512, 0))
        sheet.save(root / f"step_{step:03d}_{camera_name}.png")


def _video_frame(env, env_index: int, label: dict, step: int, progress) -> np.ndarray:
    """Build a labeled panel from the synchronized third-person and wrist RGB views."""
    camera_names = ("third_person_camera", "wrist_camera_1", "wrist_camera_2")
    tile_size = 384
    header_height = 36
    panel = Image.new("RGB", (tile_size * len(camera_names), tile_size + header_height), "black")
    draw = ImageDraw.Draw(panel)
    draw.text(
        (8, 8),
        f"{label['reset_strategy']} | {label['variant']} sample {label['sample_index']} | step {step}",
        fill="white",
    )
    for index, camera_name in enumerate(camera_names):
        rgb = env.scene.sensors[camera_name].data.output["rgb"]
        if not isinstance(rgb, torch.Tensor):
            rgb = rgb.torch
        frame = rgb[env_index, ..., :3].detach().cpu().numpy()
        if frame.dtype != np.uint8:
            scale = 255.0 if frame.max(initial=0.0) <= 1.0 else 1.0
            frame = np.clip(frame * scale, 0, 255).astype(np.uint8)
        image = Image.fromarray(frame).convert("RGB").resize((tile_size, tile_size))
        x = index * tile_size
        panel.paste(image, (x, header_height))
        draw.text((x + 8, header_height + 8), camera_name, fill="yellow")
    draw.text(
        (8, header_height + tile_size - 20),
        f"xy={float(progress.xy_distance[env_index]):.4f} m  "
        f"angle={float(progress.euler_xy_diff[env_index]):.4f} rad  "
        f"z={float(progress.z_distance[env_index]):.4f} m",
        fill="white",
    )
    return np.asarray(panel)


def _assembly_contact_force(env) -> torch.Tensor:
    """Return the largest filtered held/fixed contact-force magnitude [N]."""
    forces = env.scene.sensors["assembly_contact"].data.force_matrix_w
    if not isinstance(forces, torch.Tensor):
        forces = forces.torch
    return torch.linalg.norm(forces, dim=-1).flatten(start_dim=1).amax(dim=1)


def _capture_scene_snapshot(env, active, scene_assets, labels, name, step):
    if not (args.save_scene_snapshots or args.camera_search) or step % args.snapshot_interval:
        return []
    ids = active.nonzero(as_tuple=True)[0]
    snapshot = {
        "states": reset_state.get_reset_state(env, ids, scene_assets, is_relative=True).cpu(),
        "labels": [{**labels[i], "controller": name, "step": step, "source_env_index": i} for i in ids.tolist()],
    }
    if args.camera_search:
        from factory_camera_search import camera_pixel_counts

        snapshot["camera_counts"] = {
            camera_name: torch.from_numpy(camera_pixel_counts(env.scene.sensors[camera_name], env.num_envs))[ids.cpu()]
            for camera_name in ("wrist_camera_1", "wrist_camera_2", "third_person_camera")
        }
    return [snapshot]


def _run_controller(
    env, wrapped, name, policy, teacher_policy, states, labels, max_steps, gripper_index, counterfactual_policy=None
):
    _restore_states(env, states, labels)
    count = len(labels)
    progress_cfg = env.termination_manager.get_term_cfg("progress_context")
    progress = progress_cfg.func
    progress(env, **progress_cfg.params)
    success_threshold = float(progress_cfg.params["success_threshold"])
    held_asset_root_pos_w = env.scene["held_asset"].data.root_pos_w
    if not isinstance(held_asset_root_pos_w, torch.Tensor):
        held_asset_root_pos_w = held_asset_root_pos_w.torch
    held_asset_start_z = held_asset_root_pos_w[:count, 2].clone()
    rows = [
        {
            **label,
            "controller": name,
            "initial_success": bool(progress.is_success[i]),
            "initial_xy_error_m": float(progress.xy_distance[i]),
            "initial_orientation_error_rad": float(progress.euler_xy_diff[i]),
            "initial_z_error_m": float(progress.z_distance[i]),
            "best_xy_error_m": float(progress.xy_distance[i]),
            "best_orientation_error_rad": float(progress.euler_xy_diff[i]),
            "success": False,
            "termination": "evaluation_limit",
            "episode_steps": max_steps,
            "initial_arm_action_norm": None,
            "initial_teacher_arm_action_norm": None,
            "initial_arm_mae_vs_teacher": None,
            "initial_gripper_closed": None,
            "initial_teacher_gripper_closed": None,
            "mean_arm_mae_vs_teacher": 0.0,
            "gripper_disagreement_rate": 0.0,
            "max_lift_from_start_m": 0.0,
            "first_closed_and_lifted_30mm_step": None,
            "first_xy_aligned_step": None,
            "first_orientation_aligned_step": None,
            "best_z_error_when_aligned_m": None,
            "first_aligned_insertion_step": None,
            "first_assembly_contact_step": None,
            "peak_assembly_contact_force_n": 0.0,
        }
        for i, label in enumerate(labels)
    ]
    if args.capture_visibility:
        for row, visibility in zip(rows, _visibility_counts(env, count)):
            row.update(visibility)
    active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    active[:count] = True
    video_env = next(
        (
            index
            for index, label in enumerate(labels)
            if label["variant"] == args.video_variant and label["sample_index"] == args.video_sample_index
        ),
        None,
    )
    video_writer = None
    if args.record_videos:
        if video_env is None:
            raise ValueError(
                f"No paired state for video selection {args.video_variant}/{args.video_sample_index} "
                f"in {labels[0]['reset_strategy']}."
            )
        video_dir = Path(args.output_dir).resolve() / "videos" / labels[0]["reset_strategy"]
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"{name}_{args.video_variant}_{args.video_sample_index}.mp4"
        video_writer = imageio.get_writer(
            str(video_path),
            fps=args.video_fps,
            codec="libx264",
        )
        print(f"[VIDEO] Recording {video_path}", flush=True)
    target_ids = _prepare_visibility_trace(env, labels)
    visibility_traces = {env_index: [] for env_index in target_ids or {}}
    arm_mask = torch.ones(env.action_manager.total_action_dim, dtype=torch.bool, device=env.device)
    arm_mask[gripper_index] = False
    snapshots = []
    scene_assets = list(env.scene.articulations) + list(env.scene.rigid_objects)
    trace = []
    frame_steps = {1, 10, 25, 50, 75, 100, 150, 250, 350}
    try:
        for step in range(1, max_steps + 1):
            snapshots.extend(_capture_scene_snapshot(env, active, scene_assets, labels, name, step - 1))
            observations = wrapped.get_observations()
            if policy is None:
                actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
                if name == "arm_hold_gripper_closed":
                    actions[:, gripper_index] = -1.0
            else:
                actions = policy(observations)
            counterfactual_actions = counterfactual_policy(observations) if counterfactual_policy is not None else None
            teacher_actions = actions if name == "teacher" else teacher_policy(observations)
            arm_error = (actions[:, arm_mask] - teacher_actions[:, arm_mask]).abs().mean(dim=-1)
            arm_norm = actions[:, arm_mask].norm(dim=-1)
            teacher_arm_norm = teacher_actions[:, arm_mask].norm(dim=-1)
            gripper_closed = actions[:, gripper_index] < 0
            teacher_gripper_closed = teacher_actions[:, gripper_index] < 0
            held_asset_root_pos_w = env.scene["held_asset"].data.root_pos_w
            if not isinstance(held_asset_root_pos_w, torch.Tensor):
                held_asset_root_pos_w = held_asset_root_pos_w.torch
            lift_m = held_asset_root_pos_w[:count, 2] - held_asset_start_z
            contact_force = _assembly_contact_force(env)
            _append_visibility_trace(
                visibility_traces,
                env,
                active,
                labels,
                name,
                step,
                progress,
                lift_m,
                actions,
                counterfactual_actions,
                target_ids,
            )
            if video_writer is not None and active[video_env]:
                video_writer.append_data(_video_frame(env, video_env, labels[video_env], step, progress))
            if args.trace_peg:
                for i in active.nonzero(as_tuple=True)[0].tolist():
                    if not labels[i]["variant"].startswith("peg_insert") or labels[i]["sample_index"] >= 2:
                        continue
                    trace.append(
                        {
                            **labels[i],
                            "controller": name,
                            "step": step,
                            "xy_error_m": float(progress.xy_distance[i]),
                            "orientation_error_rad": float(progress.euler_xy_diff[i]),
                            "z_error_m": float(progress.z_distance[i]),
                            "arm_mae_vs_teacher": float(arm_error[i]),
                            "arm_action_norm": float(arm_norm[i]),
                            "gripper_action": float(actions[i, gripper_index]),
                            "teacher_gripper_action": float(teacher_actions[i, gripper_index]),
                        }
                    )
                    if step in frame_steps:
                        _save_peg_views(env, observations, name, labels[i], i, step)
            _, _, terminated, truncated, _ = env.step(actions)
            term_values = {
                term: env.termination_manager.get_term(term) for term in env.termination_manager.active_terms
            }
            for i in active.nonzero(as_tuple=True)[0].tolist():
                row = rows[i]
                if step == 1:
                    row["initial_arm_action_norm"] = float(arm_norm[i])
                    row["initial_teacher_arm_action_norm"] = float(teacher_arm_norm[i])
                    row["initial_arm_mae_vs_teacher"] = float(arm_error[i])
                    row["initial_gripper_closed"] = bool(gripper_closed[i])
                    row["initial_teacher_gripper_closed"] = bool(teacher_gripper_closed[i])
                row["mean_arm_mae_vs_teacher"] += float(arm_error[i])
                row["gripper_disagreement_rate"] += float(gripper_closed[i] != teacher_gripper_closed[i])
                row["max_lift_from_start_m"] = max(row["max_lift_from_start_m"], float(lift_m[i]))
                if row["first_closed_and_lifted_30mm_step"] is None and lift_m[i] >= 0.03 and gripper_closed[i]:
                    row["first_closed_and_lifted_30mm_step"] = step
                if row["first_xy_aligned_step"] is None and progress.xy_distance[i] < 0.0025:
                    row["first_xy_aligned_step"] = step
                if row["first_orientation_aligned_step"] is None and progress.euler_xy_diff[i] < 0.025:
                    row["first_orientation_aligned_step"] = step
                if progress.xy_distance[i] < 0.0025 and progress.euler_xy_diff[i] < 0.025:
                    aligned_z_error = abs(float(progress.z_distance[i]))
                    if row["best_z_error_when_aligned_m"] is None:
                        row["best_z_error_when_aligned_m"] = aligned_z_error
                    else:
                        row["best_z_error_when_aligned_m"] = min(row["best_z_error_when_aligned_m"], aligned_z_error)
                    if row["first_aligned_insertion_step"] is None and progress.z_distance[i] < success_threshold:
                        row["first_aligned_insertion_step"] = step
                row["peak_assembly_contact_force_n"] = max(
                    row["peak_assembly_contact_force_n"], float(contact_force[i])
                )
                if row["first_assembly_contact_step"] is None and contact_force[i] > 0.5:
                    row["first_assembly_contact_step"] = step
                row["best_xy_error_m"] = min(row["best_xy_error_m"], float(progress.xy_distance[i]))
                row["best_orientation_error_rad"] = min(
                    row["best_orientation_error_rad"], float(progress.euler_xy_diff[i])
                )
                row["final_xy_error_m"] = float(progress.xy_distance[i])
                row["final_orientation_error_rad"] = float(progress.euler_xy_diff[i])
                row["final_z_error_m"] = float(progress.z_distance[i])
                if terminated[i] or truncated[i]:
                    row["success"] = bool(term_values["success"][i])
                    row["termination"] = "+".join(term for term, values in term_values.items() if bool(values[i]))
                    row["episode_steps"] = step
            active &= ~(terminated | truncated)
            if not bool(active.any()):
                break
    finally:
        if video_writer is not None:
            video_writer.close()
    for row in rows:
        row["mean_arm_mae_vs_teacher"] /= row["episode_steps"]
        row["gripper_disagreement_rate"] /= row["episode_steps"]
    if trace:
        trace_path = Path(args.output_dir).resolve() / f"{name}_peg_trace.csv"
        with trace_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
            writer.writeheader()
            writer.writerows(trace)
    if snapshots:
        directory = Path(args.output_dir).resolve() / "scene_snapshots"
        directory.mkdir(exist_ok=True)
        torch.save(
            {"format_version": 1, "assets": scene_assets, "snapshots": snapshots},
            directory / f"{labels[0]['reset_strategy']}_{name}.pt",
        )
    _save_visibility_traces(Path(args.output_dir).resolve(), name, labels, visibility_traces)
    return rows


def _mixed_actions(observations, arm_policy, gripper_policy, gripper_index):
    actions = arm_policy(observations).clone()
    actions[:, gripper_index] = gripper_policy(observations)[:, gripper_index]
    return actions


def _student_config_for_mode(base_cfg, teacher_cfg, mode: str):
    cfg = copy.deepcopy(base_cfg)
    if mode == "depth":
        pass
    elif mode == "state_depth":
        cfg.obs_groups["student"].append("policy")
    elif mode == "state_only":
        cfg.obs_groups["student"] = ["policy"]
        cfg.student.encoder_cfg = {}
    elif mode == "full_oracle":
        cfg.obs_groups["student"] = ["policy", "perception"]
        cfg.student.encoder_cfg = {"perception": copy.deepcopy(teacher_cfg.actor.encoder_cfg["perception"])}
    else:
        raise ValueError(f"Unknown student checkpoint mode {mode!r}.")
    for encoder in cfg.student.encoder_cfg.values():
        if hasattr(encoder, "pooling"):
            encoder.pooling = "spatial_softmax"
    return cfg


def _validate_inputs() -> tuple[list[str], list[str], Path, Path | None]:
    if not 0.0 <= args.randomization_scale <= 1.0:
        raise ValueError("randomization_scale must be in [0, 1].")
    variants = args.variant or _VARIANTS
    if len(set(variants)) != len(variants):
        raise ValueError("Assembly variants must be unique.")
    if args.samples_per_variant < 1 or args.num_envs < args.samples_per_variant * len(variants):
        raise ValueError("num_envs must cover every requested variant sample.")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("max_steps must be positive.")
    if args.video_fps < 1 or args.video_sample_index < 0:
        raise ValueError("video_fps must be positive and video_sample_index must be non-negative.")
    if args.record_videos and not args.third_person:
        raise ValueError("record_videos requires --third_person so each video includes all three camera views.")
    if args.trace_visibility and (not args.capture_visibility or not args.third_person):
        raise ValueError("trace_visibility requires --capture_visibility and --third_person.")
    if args.trace_counterfactual_actions and (not args.trace_visibility or not args.student_checkpoint):
        raise ValueError("trace_counterfactual_actions requires trace_visibility and a student_checkpoint.")
    if args.mirror_baseline and not args.camera_comparison_dir:
        raise ValueError("mirror_baseline requires --camera_comparison_dir.")
    if args.camera_comparison_dir and not args.third_person:
        raise ValueError("camera_comparison_dir requires --third_person.")
    if args.snapshot_interval < 1:
        raise ValueError("snapshot_interval must be positive.")
    if args.camera_search and args.image_resolution != 128:
        raise ValueError("camera_search currently scores the 128x128 policy setup only.")
    if args.camera_search and not args.third_person:
        raise ValueError("camera_search requires --third_person.")
    if args.visibility_trace_samples < 1:
        raise ValueError("visibility_trace_samples must be positive.")
    if args.teacher_only and args.student_checkpoint:
        raise ValueError("teacher_only cannot be combined with student_checkpoint.")
    if args.policy_oracle and args.full_oracle:
        raise ValueError("policy_oracle and full_oracle are mutually exclusive.")
    if args.focused_insertion and any(name != "grasped_near_goal" for name in (args.reset_strategy or [])):
        raise ValueError("focused_insertion supports only grasped_near_goal resets.")
    if not 1 <= args.image_resolution <= 512:
        raise ValueError("image_resolution must be in [1, 512].")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (args.save_scene_snapshots or args.camera_search) and any((output_dir / "scene_snapshots").glob("*.pt")):
        raise ValueError(
            "Choose a fresh output_dir for scene capture to avoid mixing trajectories from different runs."
        )
    if args.camera_search and args.samples_per_variant < 2:
        raise ValueError("camera_search requires at least two samples per variant for the held-out split.")
    reset_strategies = args.reset_strategy or (
        ["grasped_near_goal"] if args.focused_insertion else ["start_near_assembled"]
    )
    bank_dir = Path(args.state_bank_dir).resolve() if args.state_bank_dir else None
    if bank_dir is not None:
        if bank_dir == output_dir:
            raise ValueError("state_bank_dir and output_dir must be different directories.")
        bank_config = json.loads((bank_dir / "run_config.json").read_text())
        requested = {
            "seed": args.seed,
            "state_table_size": args.state_table_size,
            "samples_per_variant": args.samples_per_variant,
            "variants": list(variants),
            "reset_strategies": reset_strategies,
            "randomization_scale": args.randomization_scale,
        }
        for field, value in requested.items():
            if bank_config[field] != value:
                raise ValueError(f"Reset bank {field}={bank_config[field]!r} does not match requested {value!r}.")
    return variants, reset_strategies, output_dir, bank_dir


def _configure_environment(variants: list[str], reset_strategies: list[str]):
    sys.argv = [sys.argv[0]]
    task_name = "IsaacContrib-Factory-Variant-Depth"
    if args.third_person:
        task_name += "-ThirdPerson"
    if args.focused_insertion:
        task_name += "-Insertion"
    elif "grasped_near_goal" in reset_strategies and set(reset_strategies).issubset(
        {"start_pick", "start_random", "grasped_near_goal"}
    ):
        task_name += "-Reach-Insertion"
    elif set(reset_strategies).issubset({"start_pick", "start_random"}):
        # These resets have sparsely valid cells in the all-phase accumulator.
        # Use the same reach-only config that generated the student's training data.
        task_name += "-Reach"
    task_name += "-Franka"
    cfg, student_cfg = resolve_task_config(task_name, "rsl_rl_distillation_cfg_entry_point")
    _, teacher_cfg = resolve_task_config("IsaacContrib-Factory-Variant-Franka", "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.events.assembly_variants.params["variant_names"] = variants
    cfg.events.reset_strategies.params["state_table_size"] = args.state_table_size
    cfg.actions.gripper_action.control_hz = 1.0
    if args.image_resolution != 128:
        camera_names = ["wrist_camera_1", "wrist_camera_2"]
        if args.third_person:
            camera_names.append("third_person_camera")
        for camera_name in camera_names:
            camera_cfg = getattr(cfg.scene, camera_name)
            camera_cfg.width = args.image_resolution
            camera_cfg.height = args.image_resolution
        for group_name in ("wrist_depth_1", "wrist_depth_2"):
            getattr(cfg.observations, group_name).image.params["output_size"] = (
                args.image_resolution,
                args.image_resolution,
            )
        if args.third_person:
            cfg.observations.third_person_depth.image.params["output_size"] = (
                args.image_resolution,
                args.image_resolution,
            )
    _scale_reset_randomization(cfg, args.randomization_scale)
    if args.capture_visibility or args.camera_search or args.camera_comparison_dir:
        cfg.scene.fixed_asset.spawn.semantic_tags = [("class", "fixed_asset")]
        cfg.scene.held_asset.spawn.semantic_tags = [("class", "held_asset")]
        camera_names = (
            ("wrist_camera_1", "wrist_camera_2", "third_person_camera")
            if args.third_person
            else ("wrist_camera_1", "wrist_camera_2")
        )
        for camera_name in camera_names:
            camera_cfg = getattr(cfg.scene, camera_name)
            camera_cfg.data_types.append("instance_segmentation")
            camera_cfg.renderer_cfg.colorize_instance_segmentation = False
    if args.trace_peg or args.record_videos or args.camera_comparison_dir:
        camera_names = (
            ("wrist_camera_1", "wrist_camera_2", "third_person_camera")
            if args.third_person
            else ("wrist_camera_1", "wrist_camera_2")
        )
        for camera_name in camera_names:
            camera_cfg = getattr(cfg.scene, camera_name)
            if "rgb" not in camera_cfg.data_types:
                camera_cfg.data_types.append("rgb")
    max_steps = args.max_steps or int(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation))
    return cfg, student_cfg, teacher_cfg, max_steps


def _load_controllers(env, wrapped, student_cfg, teacher_cfg):
    teacher_runner = OnPolicyRunner(wrapped, teacher_cfg.to_dict(), log_dir=None, device=teacher_cfg.device)
    teacher_runner.load(str(Path(args.teacher_checkpoint).resolve()))
    gripper_index = 0
    for term, dimension in zip(env.action_manager.active_terms, env.action_manager.action_term_dim):
        if term == "gripper_action":
            if dimension != 1:
                raise ValueError(f"Expected one gripper action, got {dimension}.")
            break
        gripper_index += dimension
    else:
        raise ValueError("gripper_action is absent.")
    teacher_policy = teacher_runner.get_inference_policy(device=env.device)
    controllers = (
        [] if args.teacher_only or args.no_baselines else [("zero_action", None), ("arm_hold_gripper_closed", None)]
    )
    controllers.append(("teacher", teacher_policy))
    legacy_mode = "full_oracle" if args.full_oracle else "state_depth" if args.policy_oracle else "depth"
    for checkpoint_arg in args.student_checkpoint:
        mode, checkpoint = checkpoint_arg.split("=", 1) if "=" in checkpoint_arg else (legacy_mode, checkpoint_arg)
        checkpoint_cfg = _student_config_for_mode(student_cfg, teacher_cfg, mode)
        runner = DistillationRunner(wrapped, checkpoint_cfg.to_dict(), log_dir=None, device=checkpoint_cfg.device)
        runner.load(str(Path(checkpoint).resolve()), load_cfg={"student": True, "iteration": False})
        student_policy = runner.get_inference_policy(device=env.device)
        checkpoint_path = Path(checkpoint)
        prefix = f"student_{mode}_{checkpoint_path.parent.name}_{checkpoint_path.stem}"
        controllers.append((prefix, student_policy))
        if args.hybrid_actions:
            controllers.extend(
                [
                    (
                        f"{prefix}_teacher_gripper",
                        lambda obs, student=student_policy: _mixed_actions(obs, student, teacher_policy, gripper_index),
                    ),
                    (
                        f"teacher_arm_{prefix}_gripper",
                        lambda obs, student=student_policy: _mixed_actions(obs, teacher_policy, student, gripper_index),
                    ),
                ]
            )
    return gripper_index, teacher_policy, controllers


def _evaluate_reset_strategies(env, wrapped, controllers, teacher_policy, gripper_index, reset_strategies, bank_dir):
    rows = []
    max_steps = args.max_steps or int(env.cfg.episode_length_s / (env.cfg.sim.dt * env.cfg.decimation))
    counterfactual_policy = next(
        (policy for name, policy in controllers if name.startswith("student_depth_") and policy is not None), None
    )
    with torch.inference_mode():
        for reset_strategy in reset_strategies:
            if bank_dir is None:
                states, labels = _select_states(env, reset_strategy)
            else:
                states, labels = _load_states(env, reset_strategy, bank_dir)
            torch.save(
                {"states": states.cpu(), "labels": labels}, Path(args.output_dir) / f"{reset_strategy}_states.pt"
            )
            print(
                f"[INFO] Evaluating {len(labels)} paired {reset_strategy} starts over {max_steps} steps.",
                flush=True,
            )
            for name, policy in controllers:
                result = _run_controller(
                    env,
                    wrapped,
                    name,
                    policy,
                    teacher_policy,
                    states,
                    labels,
                    max_steps,
                    gripper_index,
                    counterfactual_policy=counterfactual_policy if args.trace_counterfactual_actions else None,
                )
                rows.extend(result)
                with (Path(args.output_dir) / "episodes.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                nontrivial = [row for row in result if not row["initial_success"]]
                rate = sum(row["success"] for row in nontrivial) / len(nontrivial) if nontrivial else float("nan")
                print(
                    f"[RESULT] {name}: {sum(row['success'] for row in result)}/{len(result)} success; "
                    f"nontrivial={rate:.3f} ({len(nontrivial)} starts)",
                    flush=True,
                )
    return rows


def _write_run_config(output_dir, variants, reset_strategies, bank_dir, max_steps, cfg) -> None:
    config = {
        "teacher_checkpoint": args.teacher_checkpoint,
        "student_checkpoints": args.student_checkpoint,
        "num_envs": args.num_envs,
        "state_table_size": args.state_table_size,
        "state_bank_dir": str(bank_dir) if bank_dir is not None else None,
        "samples_per_variant": args.samples_per_variant,
        "variants": variants,
        "reset_strategies": reset_strategies,
        "randomization_scale": args.randomization_scale,
        "max_steps": max_steps,
        "hybrid_actions": args.hybrid_actions,
        "no_baselines": args.no_baselines,
        "teacher_only": args.teacher_only,
        "capture_visibility": args.capture_visibility,
        "trace_visibility": args.trace_visibility,
        "visibility_trace_samples": args.visibility_trace_samples,
        "trace_counterfactual_actions": args.trace_counterfactual_actions,
        "save_scene_snapshots": args.save_scene_snapshots or args.camera_search,
        "snapshot_interval": args.snapshot_interval,
        "camera_search": args.camera_search,
        "camera_search_rounds": args.camera_search_rounds,
        "trace_peg": args.trace_peg,
        "record_videos": args.record_videos,
        "video_variant": args.video_variant,
        "video_sample_index": args.video_sample_index,
        "video_fps": args.video_fps,
        "third_person": args.third_person,
        "focused_insertion": args.focused_insertion,
        "image_resolution": args.image_resolution,
        "policy_oracle": args.policy_oracle,
        "full_oracle": args.full_oracle,
        "seed": cfg.seed,
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    variants, reset_strategies, output_dir, bank_dir = _validate_inputs()
    cfg, student_cfg, teacher_cfg, max_steps = _configure_environment(variants, reset_strategies)
    with launch_simulation(cfg, args):
        env = ManagerBasedRLEnv(cfg=cfg)
        try:
            if args.camera_comparison_dir:
                from factory_camera_search import record_view_comparisons

                env.reset()
                record_view_comparisons(
                    env,
                    Path(args.camera_comparison_dir),
                    sample_index=args.video_sample_index,
                    mirror_baseline=args.mirror_baseline,
                )
                return
            wrapped = RslRlVecEnvWrapper(env, clip_actions=teacher_cfg.clip_actions)
            gripper_index, teacher_policy, controllers = _load_controllers(env, wrapped, student_cfg, teacher_cfg)
            _evaluate_reset_strategies(
                env, wrapped, controllers, teacher_policy, gripper_index, reset_strategies, bank_dir
            )
            if args.camera_search:
                from factory_camera_search import search_views

                search_views(
                    env, output_dir / "scene_snapshots", output_dir / "camera_search", rounds=args.camera_search_rounds
                )
        finally:
            env.close()
    _write_run_config(output_dir, variants, reset_strategies, bank_dir, max_steps, cfg)
    print(f"[INFO] Saved {output_dir / 'episodes.csv'}", flush=True)


if __name__ == "__main__":
    main()
