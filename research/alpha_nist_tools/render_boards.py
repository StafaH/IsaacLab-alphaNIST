# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render fixed board poses with Warp or path-traced OVRTX and audit held-part albedo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import EventTermCfg, ObservationGroupCfg

from isaaclab_tasks.contrib.nist.assembly_profile import AssemblyProfile
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from isaaclab_tasks.utils import resolve_task_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=("newton_warp", "ovrtx"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assemblies", nargs="+", choices=ASSEMBLY_VARIANT_NAMES, default=("nut_thread_m8", "gear_mesh_medium", "dsub")
    )
    parser.add_argument("--all", action="store_true", help="Render every assembly")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.all:
        args.assemblies = ASSEMBLY_VARIANT_NAMES
    selected = [ASSEMBLY_VARIANT_NAMES.index(name) for name in args.assemblies]
    task = "IsaacContrib-Factory-Variant-Camera-Franka"
    cfg, _ = resolve_task_config(
        task,
        None,
        overrides=[
            "presets=uniform_scene,realistic_lab_minimal",
            f"renderer={args.renderer}",
            "env.scene.eye.renderer_cfg.enable_shadows=true",
        ],
    )
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.scene.num_envs = len(selected)
    cfg.scene.eye.width, cfg.scene.eye.height = args.width, args.height
    cfg.scene.eye.data_types = ["rgb", "albedo", "instance_segmentation"]
    cfg.scene.eye.renderer_cfg.colorize_instance_segmentation = False
    cfg.scene.held_asset.spawn.semantic_tags = [("class", "held_part")]
    cfg.scene.robot.spawn.visible = False
    for name, term in vars(cfg.events).items():
        if isinstance(term, EventTermCfg) and name not in ("assembly_variants", "grasp_fixation"):
            setattr(cfg.events, name, None)
    for name, group in vars(cfg.observations).items():
        if isinstance(group, ObservationGroupCfg):
            setattr(cfg.observations, name, None)

    # Declare the same initial variant to the USD renderer and the native physics importer.
    def initial_clones(weights, count):
        size = len(ASSEMBLY_VARIANTS)
        axes = 3 if weights.shape == (size**3,) else 2
        if weights.shape != (size**axes,):
            raise ValueError(f"Unexpected clone axes: {weights.shape}")
        indices = np.asarray(selected)[np.arange(count) % len(selected)]
        return indices * sum(size**axis for axis in range(axes))

    cfg.scene.clone_cfg.clone_strategy = initial_clones
    args.output.mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg).unwrapped
        try:
            context = env.event_manager.get_term_cfg("assembly_variants").func
            context.prepare(torch.tensor(selected, device=env.device))
            context.select(None)
            origin = env.scene.env_origins.cpu().numpy()
            board = cfg.scene.nistboard.init_state
            bq = Rotation.from_quat(board.rot)
            poses = {key: [] for key in ("nistboard", "fixed_asset", "held_asset")}
            for index, variant_id in enumerate(selected):
                variant = ASSEMBLY_VARIANTS[variant_id]
                position = origin[index] + np.asarray(board.pos)
                fp = position + bq.apply(variant.board_offset.pos)
                fq = bq * Rotation.from_quat(variant.board_offset.quat)
                assembled = AssemblyProfile(variant.profile).assembled_offset
                hq = fq * Rotation.from_quat(assembled.quat) * Rotation.from_quat(variant.held_align.quat).inv()
                hp = fp + fq.apply(assembled.pos) - hq.apply(variant.held_align.pos)
                poses["nistboard"].append(np.r_[position, bq.as_quat()])
                poses["fixed_asset"].append(np.r_[fp, fq.as_quat()])
                poses["held_asset"].append(np.r_[hp, hq.as_quat()])
            for key, rows in poses.items():
                env.scene[key].write_root_pose_to_sim(
                    torch.tensor(np.asarray(rows), dtype=torch.float32, device=env.device)
                )
            eye = env.scene["eye"]
            # Retire startup captures and allow path-traced accumulation to settle.
            for _ in range(4):
                eye.update(0.0, force_recompute=True)
                _ = eye.data.output["rgb"]
            frames = {}
            for key in cfg.scene.eye.data_types:
                value = eye.data.output[key]
                frames[key] = (value.torch if hasattr(value, "torch") else value).cpu().numpy()
            info = eye.data.info["instance_segmentation"]["idToLabels"]
            ids = [int(key) for key, value in info.items() if "/HeldAsset" in str(value)]
            if not ids:
                raise AssertionError(f"Held-part instance label is missing: {info}")
            from .board_viewer import read_meshes

            camera_positions = eye.data.pos_w.torch.cpu().numpy()
            camera_rotations = eye.data.quat_w_opengl.torch.cpu().numpy()
            calibration = cfg.scene.eye.camera_calibration
            fx, fy, cx, cy = calibration["intrinsics"]
            scale_x = args.width / calibration["image_size"][1]
            scale_y = args.height / calibration["image_size"][0]
            cases = []
            for index, name in enumerate(args.assemblies):
                rgb = frames["rgb"][index, ..., :3]
                albedo = frames["albedo"][index, ..., :3]
                segmentation = frames["instance_segmentation"][index].squeeze(-1)
                mask = np.isin(segmentation, ids)
                if mask.sum() < 25:
                    raise AssertionError(f"{name}: held part is missing or occluded ({mask.sum()} pixels)")
                yy, xx = np.where(mask)
                actual_box = np.array([xx.min(), yy.min(), xx.max(), yy.max()])
                variant = ASSEMBLY_VARIANTS[selected[index]]
                points = np.concatenate([m.vertices for m in read_meshes(variant.held_asset.spawn.usd_path)[0]])
                hp = poses["held_asset"][index]
                world = Rotation.from_quat(hp[3:]).apply(points) + hp[:3]
                camera = Rotation.from_quat(camera_rotations[index]).inv().apply(world - camera_positions[index])
                uv = np.column_stack(
                    (
                        (fx * camera[:, 0] / -camera[:, 2] + cx) * scale_x,
                        (-fy * camera[:, 1] / -camera[:, 2] + cy) * scale_y,
                    )
                )
                expected_box = np.r_[uv.min(0), uv.max(0)]
                if np.any(actual_box[:2] < expected_box[:2] - 3) or np.any(actual_box[2:] > expected_box[2:] + 3):
                    raise AssertionError(
                        f"{name}: rendered part {actual_box} lies outside projected asset {expected_box}"
                    )
                colors = albedo[mask].astype(float)
                yellow = (
                    (colors[:, 0] > 100)
                    & (colors[:, 1] > 100)
                    & (colors[:, 0] > 1.25 * colors[:, 2])
                    & (colors[:, 1] > 1.25 * colors[:, 2])
                )
                if yellow.mean() > 0.01:
                    raise AssertionError(f"{name}: legacy yellow role color remains ({yellow.mean():.3f})")
                assert np.isfinite(rgb).all() and rgb.std() > 5
                Image.fromarray(rgb).save(args.output / f"{name}-rgb.png")
                Image.fromarray(albedo).save(args.output / f"{name}-albedo.png")
                Image.fromarray(mask.astype(np.uint8) * 255).save(args.output / f"{name}-mask.png")
                cases.append(
                    {
                        "assembly": name,
                        "held_pixels": int(mask.sum()),
                        "yellow_albedo_fraction": float(yellow.mean()),
                        "rendered_bbox": actual_box.tolist(),
                        "projected_bbox": expected_box.tolist(),
                    }
                )
            report = {
                "renderer": args.renderer,
                "resolution": [args.width, args.height],
                "poses": {key: np.asarray(value).tolist() for key, value in poses.items()},
                "cases": cases,
            }
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({"renderer": args.renderer, "cases": cases}), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
