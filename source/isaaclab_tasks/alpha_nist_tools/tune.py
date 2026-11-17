# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Serve interactive NIST camera placement and live camera previews in Viser."""

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import gymnasium as gym
import torch
import viser

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
import isaaclab_tasks.contrib.nist.foveated  # noqa: F401
from isaaclab_tasks.contrib.nist.foveated.camera import apply_mount_pose, load_pose
from isaaclab_tasks.utils import load_cfg_from_registry, resolve_presets

from .camera_tuning import PREVIEW_RENDERERS, CameraTuner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--num_envs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("../logs/camera-tuner"))
    parser.add_argument(
        "--camera_pose", type=Path, help="Load a pose; defaults to camera_pose.json in --output if present."
    )
    parser.add_argument(
        "--uniform", action="store_true", help="Tune fixed dense scene cameras with a fisheye/pinhole lens toggle."
    )
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--smoke", action="store_true", help="Save all renderer/resolution combinations and exit.")
    add_launcher_args(parser)
    parser.set_defaults(visualizer="none")
    args = parser.parse_args()
    if args.num_envs < 1 or not 0 < args.fps <= 30:
        parser.error("num_envs must be positive and fps must be in (0, 30]")
    pose_path = args.camera_pose or args.output / "camera_pose.json"
    initial_pose = load_pose(pose_path) if pose_path.exists() else None
    if args.camera_pose and initial_pose is None:
        parser.error(f"Camera pose does not exist: {args.camera_pose}")
    task = "IsaacEye-AlphaNIST-UniformScene-Franka" if args.uniform else "IsaacEye-AlphaNIST-FixedGaze-Franka"
    cfg = resolve_presets(load_cfg_from_registry(task, "env_cfg_entry_point"))
    cfg.play_mode()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cuda:0"
    cfg.seed = args.seed
    # Camera placement needs the same images and physical scene, without DINO inference.
    cfg.observations.vision = None
    cfg.observations.proprio = None
    cfg.events.reset_strategies.params["state_table_size"] = max(100, args.num_envs * 10)
    exported = tempfile.TemporaryDirectory(prefix="nist_camera_scene_")
    if args.uniform:
        from .uniform_preview import configure_cameras

        configure_cameras(cfg, Path(exported.name))
    else:
        cfg.scene.eye_256 = cfg.scene.eye.replace(
            prim_path="{ENV_REGEX_NS}/SceneEye_256",
            foveated_res=256,
        )
    with exported, launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg).unwrapped
        server = None
        try:
            env.reset()
            # Resume the deterministic sampled scene along with an unsaved live pose.
            for _ in range(int((initial_pose or {}).get("generation", 0))):
                env.reset()
            # Prime the shared scene before a restored pose requests the RGB path.
            with torch.inference_mode():
                eye = env.scene["eye"]
                if args.uniform:
                    eye.update(0.0, force_recompute=True)
                else:
                    apply_mount_pose(env, eye.cfg.offset.pos, eye.cfg.offset.rot, False)
            server = viser.ViserServer(host=args.host, port=args.port, label="NIST camera placement")
            tuner = CameraTuner(env, server, args.output.resolve(), initial_pose, uniform=args.uniform)
            with torch.inference_mode():
                tuner.tick()
                print(f"CAMERA_TUNER_READY http://{args.host}:{server.get_port()}", flush=True)
                if args.smoke:
                    from .uniform_preview import PREVIEW_LENSES

                    for lens in PREVIEW_LENSES if args.uniform else (None,):
                        if lens:
                            tuner.commands.put(("lens", lens))
                        for renderer in PREVIEW_RENDERERS:
                            for resolution in (128, 256):
                                tuner.commands.put(("renderer", renderer))
                                tuner.commands.put(("resolution", resolution))
                                tuner.tick()
                                tag = f"{lens}_{renderer}_{resolution}" if lens else f"{renderer}_{resolution}"
                                shutil.copyfile(args.output / "preview.png", args.output / f"{tag}.png")
                                print(f"CAMERA_TUNER_SMOKE {tag}", flush=True)
                    if args.uniform:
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
