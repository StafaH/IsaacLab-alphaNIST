# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Serve interactive NIST camera placement and live camera previews in Viser."""

import argparse
import shutil
import time
from pathlib import Path

import gymnasium as gym
import torch
import viser

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.contrib.nist.utils.camera import apply_mount_pose, load_pose
from isaaclab_tasks.utils import load_cfg_from_registry, resolve_presets

from .camera_tuning import PREVIEW_RENDERERS, CameraTuner
from .initial_scene_ranges import InitialSceneSampler
from .uniform_preview import (
    D415_PREVIEW_LENSES,
    D415_PREVIEW_RESOLUTIONS,
    PREVIEW_LENSES,
    PREVIEW_RESOLUTIONS,
    configure_cameras,
    configure_d415_cameras,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--num_envs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Directory for preview frames and saved poses.")
    parser.add_argument(
        "--camera_pose", type=Path, help="Load a pose; defaults to camera_pose.json in --output if present."
    )
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument(
        "--uniform", action="store_true", help="Tune fixed dense scene cameras with a fisheye/pinhole lens toggle."
    )
    camera.add_argument("--scene-v2", action="store_true", help="Tune the right-side D415 with RGB and depth previews.")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--smoke", action="store_true", help="Save all renderer/resolution combinations and exit.")
    add_launcher_args(parser)
    parser.set_defaults(visualizer="none")
    args = parser.parse_args()
    if args.num_envs < 1 or not 0 < args.fps <= 30:
        parser.error("num_envs must be positive and fps must be in (0, 30]")
    if args.output is None:
        args.output = Path("../camera-tuning/scene-v2" if args.scene_v2 else "../logs/camera-tuner")
    pose_path = args.camera_pose or args.output / "camera_pose.json"
    initial_pose = load_pose(pose_path) if pose_path.exists() else None
    if args.camera_pose and initial_pose is None:
        parser.error(f"Camera pose does not exist: {args.camera_pose}")
    uniform = args.uniform or args.scene_v2
    presets = ()
    if args.scene_v2:
        task = "IsaacContrib-Factory-Variant-Camera-Franka"
        presets = ("scene_v2",)
    else:
        task = "IsaacEye-AlphaNIST-UniformScene-Franka" if uniform else "IsaacEye-AlphaNIST-FixedGaze-Franka"
    lenses = D415_PREVIEW_LENSES if args.scene_v2 else PREVIEW_LENSES
    resolutions = D415_PREVIEW_RESOLUTIONS if args.scene_v2 else PREVIEW_RESOLUTIONS
    cfg = resolve_presets(load_cfg_from_registry(task, "env_cfg_entry_point"), presets)
    cfg.play_mode()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cuda:0"
    cfg.seed = args.seed
    # Camera placement needs the same images and physical scene, without DINO inference.
    cfg.observations.vision = None
    cfg.observations.proprio = None
    cfg.events.reset_strategies.params["state_table_size"] = max(100, args.num_envs * 10)
    if args.scene_v2:
        configure_d415_cameras(cfg)
    elif uniform:
        configure_cameras(cfg)
    else:
        cfg.scene.eye_256 = cfg.scene.eye.replace(
            prim_path="{ENV_REGEX_NS}/SceneEye_256",
            foveated_res=256,
        )
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg).unwrapped
        server = None
        try:
            scene_sampler = InitialSceneSampler(env) if args.scene_v2 else None
            env.reset()
            # Resume the deterministic sampled scene along with an unsaved live pose.
            pose = initial_pose or {}
            generation = int(pose.get("generation", 0))
            if scene_sampler and pose.get("initial_scene_sampled"):
                scene_sampler.reset(pose["initial_scene_ranges"], generation)
            else:
                for _ in range(generation):
                    env.reset()
            # Prime the shared scene before a restored pose requests the RGB path.
            with torch.inference_mode():
                eye = env.scene["eye"]
                if uniform:
                    eye.update(0.0, force_recompute=True)
                else:
                    apply_mount_pose(env, eye.cfg.offset.pos, eye.cfg.offset.rot, False)
            server = viser.ViserServer(host=args.host, port=args.port, label="NIST camera placement")
            tuner = CameraTuner(
                env,
                server,
                args.output.resolve(),
                initial_pose,
                uniform=uniform,
                scene_v2=args.scene_v2,
                scene_sampler=scene_sampler,
            )
            with torch.inference_mode():
                tuner.tick()
                print(f"CAMERA_TUNER_READY http://{args.host}:{server.get_port()}", flush=True)
                if args.smoke:
                    if args.scene_v2:
                        tuner.commands.put(("stream", "rgb"))
                    for lens in lenses if uniform else (None,):
                        if lens:
                            tuner.commands.put(("lens", lens))
                        for renderer in PREVIEW_RENDERERS:
                            for resolution in resolutions:
                                tuner.commands.put(("renderer", renderer))
                                tuner.commands.put(("resolution", resolution))
                                tuner.tick()
                                tag = f"{lens}_{renderer}_{resolution}" if lens else f"{renderer}_{resolution}"
                                shutil.copyfile(args.output / "preview.png", args.output / f"{tag}.png")
                                print(f"CAMERA_TUNER_SMOKE {tag}", flush=True)
                                if args.scene_v2:
                                    tuner.commands.put(("stream", "depth"))
                                    tuner.tick()
                                    shutil.copyfile(args.output / "preview.png", args.output / f"{tag}_depth.png")
                                    print(f"CAMERA_TUNER_SMOKE {tag}_depth", flush=True)
                                    tuner.commands.put(("stream", "rgb"))
                    if uniform:
                        import numpy as np

                        # Exercise the same queued actions as the browser: move the
                        # physical camera, resample, and save the selected lens.
                        tuner.commands.put(("renderer", "newton"))
                        tuner.commands.put(("resolution", 128))
                        tuner.tick()
                        original_position = tuner.position.copy()
                        before = tuner.preview.image.copy()
                        tuner.commands.put(("pose", (original_position + np.array([0.05, 0, 0]), tuner.quaternion)))
                        tuner.tick()
                        assert not np.array_equal(before, tuner.preview.image), (
                            "Moving the mount did not change the view"
                        )
                        tuner.commands.put(("reset", None))
                        tuner.commands.put(("save", None))
                        tuner.tick()
                        saved = load_pose(args.output / "camera_pose.json")
                        assert saved["preview_lens"] == tuner.lens
                        assert not saved["preview_track_goal"]
                        print("CAMERA_TUNER_SMOKE pose/reset/save passed", flush=True)
                while not args.smoke:
                    started = time.monotonic()
                    tuner.tick()
                    time.sleep(max(0, 1 / args.fps - (time.monotonic() - started)))
        except KeyboardInterrupt:
            pass
        finally:
            if server is not None:
                server.stop()
            env.close()


if __name__ == "__main__":
    main()
