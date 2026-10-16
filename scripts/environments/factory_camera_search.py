# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Screen external camera poses on fixed scene snapshots from the paired evaluator.

Scores measure whole-asset coverage at the student resolution, not socket-hole
visibility. All poses retain the baseline intrinsics. Candidate coordinates are
relative to the environment origin; proposed mounts need physical review.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np


def broad_views(center: np.ndarray) -> list[dict]:
    """Generate 96 look-at views around a workspace center [m]."""
    return [
        _view(center, azimuth, elevation, distance)
        for azimuth, elevation, distance in itertools.product(
            np.arange(0, 360, 45), (20, 35, 50, 65), (0.55, 0.75, 0.95)
        )
    ]


def _view(center, azimuth, elevation, distance):
    az, el = np.deg2rad([azimuth, elevation])
    eye = center + distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return {
        "eye": eye.tolist(),
        "target": center.tolist(),
        "azimuth_deg": float(azimuth % 360),
        "elevation_deg": float(elevation),
        "distance_m": float(distance),
    }


def refine_views(views: list[dict], parents: list[int], count: int, round_index: int) -> list[dict]:
    """Refine distinct single-view and complementary pair candidates deterministically."""
    rng = np.random.default_rng(29 + round_index)
    proposals = []
    for index in range(count):
        parent = views[parents[index % len(parents)]]
        # The calibrated baseline has no spherical parameterization.
        center = np.asarray(parent["target"])
        offset = np.asarray(parent["eye"]) - center
        distance = np.linalg.norm(offset)
        azimuth = np.rad2deg(np.arctan2(offset[1], offset[0]))
        elevation = np.rad2deg(np.arcsin(offset[2] / distance))
        scale = 0.5 ** (round_index - 1)
        proposals.append(
            _view(
                center,
                azimuth + rng.uniform(-22.5, 22.5) * scale,
                np.clip(elevation + rng.uniform(-10, 10) * scale, 10, 80),
                np.clip(distance + rng.uniform(-0.1, 0.1) * scale, 0.4, 1.1),
            )
        )
    return proposals


def frame_weights(labels: list[dict], validation: bool) -> np.ndarray:
    """Balance controller/reset/asset groups and episodes; split matched starts together."""
    episodes = {}
    for i, label in enumerate(labels):
        if bool(label["sample_index"] % 2) != validation:
            continue
        key = (label["controller"], label["reset_strategy"], label["variant"], label["sample_index"])
        episodes.setdefault(key, []).append(i)
    if not episodes:
        raise ValueError("Camera search needs both even and odd sample indices (at least two starts per asset).")
    groups = {}
    for key in episodes:
        groups[key[:3]] = groups.get(key[:3], 0) + 1
    weights = np.zeros(len(labels))
    for key, indices in episodes.items():
        weights[indices] = 1 / (len(groups) * groups[key[:3]] * len(indices))
    return weights


def rank_views(counts: np.ndarray, wrist_counts: np.ndarray, weights: np.ndarray, pixel_target: int = 16):
    """Rank one or two external views by balanced joint fixed/held asset coverage.

    Args:
        counts: Valid-depth asset pixels, shape [views, frames, fixed/held].
        wrist_counts: Best of the two wrist pixel counts, shape [frames, fixed/held].
        weights: Normalized weights for selection frames; zero for held-out frames.
        pixel_target: Saturation threshold in output pixels; a screening heuristic.
    """
    quality = np.clip(np.maximum(counts, wrist_counts[None]) / pixel_target, 0, 1)
    singles = quality.min(axis=-1) @ weights
    pairs = [
        (
            float(
                np.minimum(np.maximum(quality[i], quality[j])[:, 0], np.maximum(quality[i], quality[j])[:, 1]) @ weights
            ),
            i,
            j,
        )
        for i in range(len(counts))
        for j in range(i + 1, len(counts))
    ]
    return singles, sorted(pairs, reverse=True)


def _tensor(value):
    import torch

    return value if isinstance(value, torch.Tensor) else value.torch


def camera_pixel_counts(camera, count):
    """Count fixed and held asset pixels with valid depth at policy resolution."""
    import torch
    import torch.nn.functional as F

    segmentation = _tensor(camera.data.output["instance_segmentation"])[:count, ..., 0]
    depth = _tensor(camera.data.output["depth"])[:count, ..., 0]
    segmentation = F.interpolate(segmentation[:, None].float(), (128, 128), mode="nearest")[:, 0].long()
    valid = torch.isfinite(depth) & (depth >= 0.05) & (depth <= 2.0)
    valid = F.interpolate(valid[:, None].float(), (128, 128), mode="nearest")[:, 0].bool()
    mapping = {label: int(key) for key, label in camera.data.info["instance_segmentation"]["idToLabels"].items()}
    result = np.zeros((count, 2), dtype=np.int32)
    for j, asset in enumerate(("FixedAsset", "HeldAsset")):
        # Newton renders each physics world independently. Mesh-variant prototypes
        # retain source USD paths, so their IDs are not indexed by the rendered env.
        if camera.cfg.renderer_cfg.renderer_type == "newton_warp":
            ids = [value for path, value in mapping.items() if path.endswith(f"/{asset}")]
            if not ids:
                raise RuntimeError(f"Missing segmentation identity for {asset}")
            mask = torch.isin(segmentation, torch.tensor(ids, device=segmentation.device))
            result[:, j] = (mask & valid).sum(dim=(1, 2)).cpu().numpy()
        else:
            for i in range(count):
                path = f"/World/envs/env_{i}/{asset}"
                if path not in mapping:
                    raise RuntimeError(f"Missing segmentation identity: {path}")
                result[i, j] = int(((segmentation[i] == mapping[path]) & valid[i]).sum())
    return result


def _depth_preview(camera, label: str, env_index: int):
    """Render an annotated depth preview at the policy resolution."""
    import torch.nn.functional as F
    from PIL import Image, ImageDraw

    depth = (
        F.interpolate(
            _tensor(camera.data.output["depth"])[env_index : env_index + 1].permute(0, 3, 1, 2),
            (128, 128),
            mode="nearest",
        )[0, 0]
        .cpu()
        .numpy()
    )
    valid = np.isfinite(depth) & (depth >= 0.05) & (depth <= 2)
    gray = np.where(valid, 255 * (1 - np.clip(np.nan_to_num(depth), 0, 2) / 2), 0).astype(np.uint8)
    pixels = np.repeat(gray[..., None], 3, axis=-1)
    segmentation = (
        F.interpolate(
            _tensor(camera.data.output["instance_segmentation"])[env_index : env_index + 1].permute(0, 3, 1, 2).float(),
            (128, 128),
            mode="nearest",
        )[0, 0]
        .cpu()
        .numpy()
    )
    mapping = camera.data.info["instance_segmentation"]["idToLabels"]
    for asset, color in (("FixedAsset", (255, 80, 255)), ("HeldAsset", (80, 255, 80))):
        ids = [int(key) for key, path in mapping.items() if path.endswith(f"/{asset}")]
        pixels[np.isin(segmentation, ids) & valid] = color
    image = Image.fromarray(pixels).resize((256, 256), Image.Resampling.NEAREST)
    tile = Image.new("RGB", (256, 292))
    tile.paste(image)
    ImageDraw.Draw(tile).text((4, 258), label, fill="white")
    return tile


def search_views(env, snapshot_dir: Path, output_dir: Path, rounds: int = 3) -> None:
    """Replay full scenes without physics stepping, then score external camera candidates.

    Saves every raw pixel count and episode label for reanalysis. The baseline
    camera pose is restored on exit. Selection uses even sample indices only;
    odd indices are held out and never influence refinement.
    """
    import torch

    from isaaclab_tasks.contrib.nist.utils import reset_state

    output_dir.mkdir(parents=True, exist_ok=True)
    banks = [torch.load(path, weights_only=True, map_location="cpu") for path in sorted(snapshot_dir.glob("*.pt"))]
    if not banks:
        raise ValueError(f"No scene snapshots in {snapshot_dir}")
    assets = list(env.scene.articulations) + list(env.scene.rigid_objects)
    if any(bank["format_version"] != 1 or bank["assets"] != assets for bank in banks):
        raise ValueError("Scene snapshot schema does not match the current scene.")
    snapshots = [snapshot for bank in banks for snapshot in bank["snapshots"]]
    states = torch.cat([snapshot["states"] for snapshot in snapshots])
    labels = [label for snapshot in snapshots for label in snapshot["labels"]]
    reference_counts = (
        {
            name: torch.cat([snapshot["camera_counts"][name] for snapshot in snapshots]).numpy()
            for name in ("wrist_camera_1", "wrist_camera_2", "third_person_camera")
        }
        if all("camera_counts" in snapshot for snapshot in snapshots)
        else {}
    )
    train_weights = frame_weights(labels, False)
    validation_weights = frame_weights(labels, True)
    camera = env.scene.sensors["third_person_camera"]
    original_pos = _tensor(camera.data.pos_w).clone()
    original_quat = _tensor(camera.data.quat_w_world).clone()

    batch_starts = np.cumsum([0] + [len(snapshot["labels"]) for snapshot in snapshots[:-1]]).tolist()

    def restore(start):
        batch_index = int(np.searchsorted(batch_starts, start, side="right") - 1)
        snapshot = snapshots[batch_index]
        batch = snapshot["states"].to(env.device)
        ids = torch.tensor([label["source_env_index"] for label in snapshot["labels"]], device=env.device)
        reset_state.set_reset_state(env, batch, ids, assets, is_relative=True)
        env.scene.write_data_to_sim()
        env.sim.forward()
        for sensor in env.scene.sensors.values():
            sensor.reset()
        env.sim.render()
        # Replay does not advance RenderContext's physics-step cache key.
        renderers = {
            id(sensor._renderer): sensor._renderer
            for sensor in env.scene.sensors.values()
            if hasattr(sensor, "_renderer")
        }
        for renderer in renderers.values():
            renderer.update_transforms()
            renderer.update_geometries()
        return ids.cpu().numpy()

    restore(0)
    center = (_tensor(env.scene["fixed_asset"].data.root_pos_w)[0] - env.scene.env_origins[0]).cpu().numpy()
    baseline = {
        "eye": (original_pos[0] - env.scene.env_origins[0]).cpu().tolist(),
        "target": center.tolist(),
        "quaternion_xyzw_world": original_quat[0].cpu().tolist(),
    }
    views = [baseline] + broad_views(center)
    replay_max_pixel_error = 0
    all_counts = []
    wrists = np.zeros((len(labels), 2), dtype=np.int32)
    try:
        for round_index in range(rounds):
            first = len(all_counts)
            counts = np.zeros((len(views) - first, len(labels), 2), dtype=np.int32)
            for start in batch_starts:
                source_ids = restore(start)
                count = len(source_ids)
                if round_index == 0:
                    for name in ("wrist_camera_1", "wrist_camera_2"):
                        if reference_counts:
                            error = np.abs(
                                camera_pixel_counts(env.scene.sensors[name], env.num_envs)[source_ids]
                                - reference_counts[name][start : start + count]
                            ).max()
                            replay_max_pixel_error = max(replay_max_pixel_error, int(error))
                            if error > 2:
                                print(f"[REPLAY CHECK] {name}, batch {start}: {error} pixels", flush=True)
                    wrists[start : start + count] = np.maximum(
                        camera_pixel_counts(env.scene.sensors["wrist_camera_1"], env.num_envs)[source_ids],
                        camera_pixel_counts(env.scene.sensors["wrist_camera_2"], env.num_envs)[source_ids],
                    )
                for local_index, view in enumerate(views[first:]):
                    if first + local_index == 0:
                        camera.set_world_poses(original_pos, original_quat, convention="world")
                    else:
                        eye = torch.tensor(view["eye"], device=env.device) + env.scene.env_origins
                        target = torch.tensor(view["target"], device=env.device) + env.scene.env_origins
                        camera.set_world_poses_from_view(eye, target)
                    camera.reset()
                    env.sim.render()
                    counts[local_index, start : start + count] = camera_pixel_counts(camera, env.num_envs)[source_ids]
                print(
                    f"[CAMERA SEARCH] Round {round_index + 1}: {min(start + count, len(states))}/{len(states)} frames",
                    flush=True,
                )
            all_counts.extend(counts)
            array = np.stack(all_counts)
            if round_index == 0 and reference_counts:
                replay_max_pixel_error = max(
                    replay_max_pixel_error, int(np.abs(array[0] - reference_counts["third_person_camera"]).max())
                )
                if replay_max_pixel_error > 2:
                    raise RuntimeError(
                        f"Scene replay changed target pixel counts by {replay_max_pixel_error}; "
                        "camera rankings are not valid until replay matches capture."
                    )
            singles, pairs = rank_views(array, wrists, train_weights)
            heldout, heldout_pairs = rank_views(array, wrists, validation_weights)
            pair_validation = {(i, j): score for score, i, j in heldout_pairs}
            best = np.argsort(-singles, kind="stable")
            report = {
                "metric": "Whole-asset valid-depth coverage; NOT socket-opening visibility or policy success",
                "split": "Even sample indices: selection; odd: held-out validation (matched controllers share split)",
                "replay_max_pixel_error": replay_max_pixel_error if reference_counts else None,
                "pixel_target": 16,
                "frames": len(labels),
                "views": views,
                "single_ranking": [
                    {"view": int(i), "selection": float(singles[i]), "validation": float(heldout[i])} for i in best
                ],
                "pair_ranking": [
                    {"views": [i, j], "selection": score, "validation": pair_validation[i, j]} for score, i, j in pairs
                ],
                "wrist_only_score": float(np.clip(wrists / 16, 0, 1).min(axis=-1) @ train_weights),
            }
            (output_dir / "ranking.json").write_text(json.dumps(report, indent=2) + "\n")
            (output_dir / "frame_labels.json").write_text(json.dumps(labels, indent=2) + "\n")
            np.savez_compressed(
                output_dir / "pixel_counts.npz",
                external=array,
                wrists=wrists,
                selection_weights=train_weights,
                validation_weights=validation_weights,
            )
            if round_index + 1 < rounds:
                parents = list(dict.fromkeys([*best[:4].tolist(), *[i for _, a, b in pairs[:4] for i in (a, b)]]))
                views.extend(refine_views(views, parents, 64 if round_index == 0 else 32, round_index + 1))
        from PIL import Image

        selected = list(dict.fromkeys([0, int(best[0]), pairs[0][1], pairs[0][2]]))
        frame_indices = list(dict.fromkeys([0, len(states) // 2, len(states) - 1]))
        preview = Image.new("RGB", (256 * len(selected), 292 * len(frame_indices)))
        for row, frame in enumerate(frame_indices):
            restore(frame)
            for column, index in enumerate(selected):
                view = views[index]
                if index == 0:
                    camera.set_world_poses(original_pos, original_quat, convention="world")
                else:
                    camera.set_world_poses_from_view(
                        torch.tensor(view["eye"], device=env.device) + env.scene.env_origins,
                        torch.tensor(view["target"], device=env.device) + env.scene.env_origins,
                    )
                camera.reset()
                env.sim.render()
                label = labels[frame]
                title = f"View {index}, step {label['step']}\n{label['variant']}"
                preview.paste(_depth_preview(camera, title, label["source_env_index"]), (256 * column, 292 * row))
        preview.save(output_dir / "depth_preview.png")
    finally:
        camera.set_world_poses(original_pos, original_quat, convention="world")
        camera.reset()
        env.sim.render()


def mirror_camera_xz(position: np.ndarray, quaternion_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a world-convention camera across Y=0, retaining a right-handed frame.

    Args:
        position: Camera position [m], shape [3].
        quaternion_xyzw: Unit camera-to-world quaternion, shape [4].

    Returns:
        Mirrored position [m] and XYZW quaternion. With S=diag(1,-1,1),
        R_mirror=S R S: forward (+X) and up (+Z) reflect across the plane,
        while local left (+Y) reverses to preserve a proper rotation.
    """
    position = np.asarray(position, dtype=float)
    quaternion_xyzw = np.asarray(quaternion_xyzw, dtype=float)
    if position.shape != (3,) or quaternion_xyzw.shape != (4,):
        raise ValueError("Expected position [3] and quaternion [4].")
    if not np.isfinite(position).all() or not np.isfinite(quaternion_xyzw).all():
        raise ValueError("Camera pose must be finite.")
    if not np.isclose(np.linalg.norm(quaternion_xyzw), 1, atol=1e-5):
        raise ValueError("Camera quaternion must be normalized.")
    return position * [1, -1, 1], quaternion_xyzw * [-1, 1, -1, 1]


def record_view_comparisons(env, run_dir: Path, sample_index: int = 1, mirror_baseline: bool = False) -> None:
    """Record baseline/selected-view RGB and depth on identical saved trajectories.

    Frames retain their captured control-step timing. Only sampled physical
    states are available; no interpolation or new policy inference is performed.
    """
    import imageio.v2 as imageio
    import torch
    from PIL import Image, ImageDraw

    from isaaclab_tasks.contrib.nist.utils import reset_state

    config = json.loads((run_dir / "run_config.json").read_text())
    camera = env.scene.sensors["third_person_camera"]
    original_pos = _tensor(camera.data.pos_w).clone()
    original_quat = _tensor(camera.data.quat_w_world).clone()
    if mirror_baseline:
        baseline_position = (original_pos[0] - env.scene.env_origins[0]).cpu().numpy()
        baseline_quaternion = original_quat[0].cpu().numpy()
        if baseline_quaternion[3] < 0:
            baseline_quaternion = -baseline_quaternion
        mirrored_position, mirrored_quaternion = mirror_camera_xz(baseline_position, baseline_quaternion)
        views = [
            None,
            None,
            {"eye": baseline_position.tolist(), "quaternion_xyzw_world": baseline_quaternion.tolist()},
            {"eye": mirrored_position.tolist(), "quaternion_xyzw_world": mirrored_quaternion.tolist()},
        ]
        titles = ["Wrist 1", "Wrist 2", "Baseline external", "Mirrored external"]
        cameras = [env.scene.sensors["wrist_camera_1"], env.scene.sensors["wrist_camera_2"], camera, camera]
        output = run_dir / "mirrored_baseline_videos"
        output.mkdir(exist_ok=True)
        (output / "camera_poses.json").write_text(
            json.dumps(
                {
                    "convention": "world",
                    "quaternion_order": "xyzw",
                    "reflection_plane": "Y=0",
                    "baseline": views[2],
                    "mirrored": views[3],
                },
                indent=2,
            )
            + "\n"
        )
    else:
        report = json.loads((run_dir / "camera_search" / "ranking.json").read_text())
        selected = [0, report["single_ranking"][0]["view"], *report["pair_ranking"][0]["views"]]
        views = [report["views"][index] for index in selected]
        titles = [
            f"{title} (view {index})"
            for title, index in zip(["Baseline", "Selected single", "Selected pair A", "Selected pair B"], selected)
        ]
        cameras = [camera] * 4
        output = run_dir / "camera_search" / "videos"
        output.mkdir(exist_ok=True)
    assets = list(env.scene.articulations) + list(env.scene.rigid_objects)
    fps = 1 / (config["snapshot_interval"] * env.cfg.sim.dt * env.cfg.decimation)
    try:
        for path in sorted((run_dir / "scene_snapshots").glob("*.pt")):
            bank = torch.load(path, weights_only=True, map_location="cpu")
            if bank["format_version"] != 1 or bank["assets"] != assets:
                raise ValueError(f"Scene schema mismatch: {path}")
            writers = {}
            try:
                for snapshot in bank["snapshots"]:
                    selected_labels = [label for label in snapshot["labels"] if label["sample_index"] == sample_index]
                    if not selected_labels:
                        continue
                    ids = torch.tensor([label["source_env_index"] for label in snapshot["labels"]], device=env.device)
                    reset_state.set_reset_state(env, snapshot["states"].to(env.device), ids, assets, is_relative=True)
                    env.scene.write_data_to_sim()
                    env.sim.forward()
                    env.sim.render()
                    camera._renderer.update_transforms()
                    camera._renderer.update_geometries()
                    frames = {label["source_env_index"]: Image.new("RGB", (1024, 592)) for label in selected_labels}
                    for column, (view, title, view_camera) in enumerate(zip(views, titles, cameras)):
                        if view is not None:
                            eye = torch.tensor(view["eye"], device=env.device) + env.scene.env_origins
                            if "quaternion_xyzw_world" in view:
                                quaternion = torch.tensor(view["quaternion_xyzw_world"], device=env.device).repeat(
                                    env.num_envs, 1
                                )
                                view_camera.set_world_poses(eye, quaternion, convention="world")
                            else:
                                target = torch.tensor(view["target"], device=env.device) + env.scene.env_origins
                                view_camera.set_world_poses_from_view(eye, target)
                        view_camera.reset()
                        env.sim.render()
                        rgb = _tensor(view_camera.data.output["rgb"]).cpu().numpy()
                        if mirror_baseline and view is not None and snapshot["labels"][0]["step"] == 0:
                            torch.testing.assert_close(_tensor(view_camera.data.pos_w), eye, atol=1e-4, rtol=0)
                            actual_quaternion = _tensor(view_camera.data.quat_w_world)
                            alignment = (actual_quaternion * quaternion).sum(dim=-1).abs()
                            torch.testing.assert_close(alignment, torch.ones_like(alignment), atol=1e-5, rtol=0)
                        for label in selected_labels:
                            env_index = label["source_env_index"]
                            frame = frames[env_index]
                            frame.paste(Image.fromarray(rgb[env_index, ..., :3]).resize((256, 256)), (column * 256, 32))
                            frame.paste(
                                _depth_preview(view_camera, "Depth: fixed=magenta; held=green", env_index),
                                (column * 256, 288),
                            )
                            draw = ImageDraw.Draw(frame)
                            draw.text((column * 256 + 4, 4), title, fill="white")
                    for label in selected_labels:
                        variant = label["variant"]
                        if variant not in writers:
                            video_path = output / f"{path.stem}_{variant}_sample{sample_index}.mp4"
                            writers[variant] = imageio.get_writer(
                                str(video_path), fps=fps, codec="libx264", macro_block_size=1
                            )
                            print(f"[CAMERA VIDEO] {video_path}", flush=True)
                        frame = frames[label["source_env_index"]]
                        ImageDraw.Draw(frame).text(
                            (4, 578),
                            f"{label['controller']} | {label['reset_strategy']} | {variant} | "
                            f"step {label['step']} | sampled replay",
                            fill="white",
                        )
                        writers[variant].append_data(np.asarray(frame))
            finally:
                for writer in writers.values():
                    writer.close()
    finally:
        camera.set_world_poses(original_pos, original_quat, convention="world")
        camera.reset()
        env.sim.render()
