# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build a dated comparison from pinned, complete multi-camera replay captures.

This creates report inputs only. Import into research notes with build_site.py
--snapshot after explicitly registering the new article in collection.json.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import shutil
import struct
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from isaaclab.utils.io import load_yaml

from alpha_nist_tools.browser_replay import ASSETS
from alpha_nist_tools.report.publish_browser_replay import digest, validate_capture
from alpha_nist_tools.report.saved_config import load_saved_field


def read_packet(path: Path) -> dict[str, np.ndarray]:
    raw = gzip.decompress(base64.b64decode(path.read_text().split(" = '")[-1].split("'")[0]))
    length = struct.unpack_from("<I", raw)[0]
    header = json.loads(raw[4 : 4 + length])
    return {
        key: np.frombuffer(
            raw, dtype=value["dtype"], count=int(np.prod(value["shape"])), offset=4 + length + value["offset"]
        ).reshape(value["shape"])
        for key, value in header["arrays"].items()
    }


def validate_views(capture: Path, manifest: dict, evaluation: dict) -> dict:
    """Check every pose/mask, and independently derive uniform pinhole rays."""
    views = manifest.get(
        "views",
        [
            dict(
                name="eye",
                projection="foveated",
                width=manifest["width"],
                height=manifest["height"],
                directions="directions",
                camera="camera",
                mask="mask",
            )
        ],
    )
    scene = read_packet(capture / "browser/scene.js")
    ray_error = {}
    for view in views:
        width, height = view["width"], view["height"]
        directions = scene[view["directions"]]
        if directions.shape != (width * height, 3) or not np.isfinite(directions).all():
            raise ValueError("Invalid camera ray lookup")
        np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1, atol=1e-5)
        if view["projection"] == "uniform":
            cfg = evaluation["cameras"][view["name"]]["camera_calibration"]
            if cfg["model"] != "pinhole" or any(cfg["distortion"]):
                raise ValueError("This independent calibration check expects a distortion-free pinhole")
            old_h, old_w = cfg["image_size"]
            fx, fy, cx, cy = cfg["intrinsics"]
            sx, sy = width / old_w, height / old_h
            fx, fy, cx, cy = fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
            y, x = np.mgrid[:height, :width]
            expected = np.stack(((x - cx) / fx, -(y - cy) / fy, -np.ones_like(x)), -1).reshape(-1, 3)
            expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
            ray_error[view["name"]] = float(np.max(np.abs(expected - directions)))
            np.testing.assert_allclose(directions, expected, atol=1e-6)
    moving_wrist = False
    for case in manifest["cases"]:
        arrays = read_packet(capture / "browser/episodes" / (case["id"] + ".js"))
        if not np.isfinite(arrays["bodies"]).all():
            raise ValueError("Nonfinite recorded geometry")
        for view in views:
            camera, mask = arrays[view["camera"]], arrays[view["mask"]]
            if camera.shape != (case["frames"], 7) or not np.isfinite(camera).all():
                raise ValueError("Invalid camera trajectory")
            np.testing.assert_allclose(np.linalg.norm(camera[:, 3:], axis=-1), 1, atol=1e-4)
            if mask.shape != (case["frames"], (view["width"] * view["height"] + 7) // 8):
                raise ValueError("Invalid per-view visibility mask")
            if view["projection"] == "uniform" and view["name"] == "eye":
                if np.max(np.abs(camera - camera[0])) > 1e-4:
                    raise ValueError("Uniform scene camera moved")
            if view["name"] == "wrist_eye" and np.max(np.abs(camera - camera[0])) > 0.01:
                moving_wrist = True
    if any(view["name"] == "wrist_eye" for view in views):
        if not moving_wrist or evaluation["wrist_mount_max_error_m"] > 1e-4:
            raise ValueError("Wrist camera motion or hand-mount validation failed")
    return dict(views=views, all_poses_finite=True, independent_ray_max_error=ray_error, moving_wrist=moving_wrist)


def build(spec_path: Path, output: Path) -> None:
    spec = json.loads(spec_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    models, evidence, identities = [], [], None
    for item in spec["models"]:
        key, capture = item["id"], Path(item["capture"])
        if not key.replace("-", "").isalnum():
            raise ValueError("Invalid model identifier")
        evaluation, manifest, audit = validate_capture(capture)
        audit["camera_validation"] = validate_views(capture, manifest, evaluation)
        identity = [(c["variant"], c["reset"], c["trial"], c["slot"]) for c in evaluation["cases"]]
        matched = (evaluation["reset_bank_sha256"], evaluation["seed"], identity)
        if identities is not None and identities != matched:
            raise ValueError("Models must replay the same frozen starts in the same order")
        identities = matched
        checkpoint = Path(evaluation["checkpoint"])
        if digest(checkpoint) != evaluation["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum differs from captured policy")
        acquisition = json.loads((checkpoint.parent / "acquisition.json").read_text())
        if acquisition["sha256"] != evaluation["checkpoint_sha256"]:
            raise ValueError("Acquisition does not describe the captured checkpoint")
        agent = load_yaml(str(capture / "agent.yaml"))
        train_envs = load_saved_field(checkpoint.parent / "params/env.yaml", "scene", "num_envs")
        world_size = agent.get("multi_gpu", {}).get("world_size", 1)
        description = (
            f"{item['label']} · checkpoint {evaluation['checkpoint_iteration']:,} · "
            f"{train_envs:,} training envs/GPU · {world_size} GPUs · "
            f"captured {evaluation['captured_at_utc'][:19]} UTC. Unequal training progress."
        )
        manifest["scene_file"] = f"replay-{key}-scene.js"
        shutil.copy2(capture / "browser/scene.js", output / manifest["scene_file"])
        for case in manifest["cases"]:
            filename = f"replay-{key}-{case['id']}.js"
            shutil.copy2(capture / "browser/episodes" / (case["id"] + ".js"), output / filename)
            case["episode_file"] = filename
        models.append(dict(id=key, label=item["label"], description=description, manifest=manifest))
        for filename in (
            "evaluation.json",
            "traces.json.gz",
            "reset-comparison.json",
            "agent.yaml",
            "record_ppo_snapshot.py",
            "termination_audit.py",
        ):
            shutil.copy2(capture / filename, output / f"{key}-{filename}")
        shutil.copy2(checkpoint.parent / "acquisition.json", output / f"{key}-acquisition.json")
        shutil.copy2(checkpoint.parent / "params/env.yaml", output / f"{key}-env.yaml")
        evidence.append(
            dict(
                id=key,
                label=item["label"],
                description=description,
                acquisition=acquisition,
                capture=str(capture.resolve()),
                captured_at_utc=evaluation["captured_at_utc"],
                checkpoint_iteration=evaluation["checkpoint_iteration"],
                audit=audit,
                cameras=evaluation.get("cameras", {"eye": evaluation["camera"]}),
                gaze_mode=evaluation["gaze_mode"],
                comparison=evaluation["reset_comparison"],
                train_envs_per_gpu=train_envs,
                world_size=world_size,
                rollout_steps=agent["num_steps_per_env"],
                actor=agent["actor"],
                wrist_mount_max_error_m=evaluation.get("wrist_mount_max_error_m"),
            )
        )
    if len({m["id"] for m in models}) != len(models):
        raise ValueError("Duplicate model identifiers")
    bundle = dict(version=1, models=models)
    (output / "replay-manifest.js").write_text("window.REPLAY_MANIFEST = " + json.dumps(bundle) + ";\n")
    shutil.copy2(ASSETS / "app.js", output / "replay-app.js")
    shutil.copy2(ASSETS / "THIRD_PARTY_LICENSES.txt", output / "THIRD_PARTY_LICENSES.txt")
    shutil.copy2(ASSETS / "app.src.js", output / "app.src.js")
    shutil.copy2(ASSETS / "index.html", output / "replay.template.html")
    shutil.copy2(ASSETS.parent / "browser_replay.py", output / "browser_replay.py")
    shutil.copy2(Path(spec["models"][0]["capture"]) / "reset-bank.pt", output / "reset-bank.pt")
    viewer = (
        (ASSETS / "index.html")
        .read_text()
        .replace('src="manifest.js"', 'src="replay-manifest.js"')
        .replace('src="app.js"', 'src="replay-app.js"')
    )
    (output / "replay-index.html").write_text(viewer)
    (output / "comparison.json").write_text(json.dumps(evidence, indent=2) + "\n")
    shutil.copy2(spec_path, output / "capture-spec.json")
    shutil.copy2(Path(__file__), output / "camera_comparison.py")
    (output / "report.html").write_text(
        report(
            evidence,
            spec["date"],
            spec.get("snapshot_note", "Checkpoint identities and capture times are listed below."),
        )
    )
    (output / "REFRESH.txt").write_text(
        "Refresh without modifying an archived snapshot\n\n"
        "1. Confirm the currently active run for each model, then download into a NEW directory:\n"
        "   python -m alpha_nist_tools.report.download_checkpoint --run ENTITY/PROJECT/RUN --task TASK --output NEW_CHECKPOINT_DIR\n"  # noqa: E501
        "2. Capture each model using its explicit task and the SAME frozen reset bank:\n"
        "   python -m alpha_nist_tools.report.record_ppo_snapshot --checkpoint MODEL --task TASK --run_id RUN_ID "
        "--dino_checkpoint DINO_DIR --reset_bank RESET_BANK --output NEW_CAPTURE_DIR "
        "--format browser --episode_mode fixed --all_tasks --trials 3 --exclude_reset start_pick --num_envs 360 --device cuda:0 --visualizer none\n"  # noqa: E501
        "3. Copy capture-spec.json, update selected capture directories and date, then run:\n"
        "   python -m alpha_nist_tools.report.camera_comparison --spec NEW_SPEC --output NEW_REPORT_INPUTS\n"
        "4. Validate offline playback and capture a preview.png. Explicitly register a new report revision "
        "in research-notes collection.json, then run build_site.py --snapshot ARTICLE_ID.\n\n"
        "The builder verifies every capture's frozen bank, checkpoint, diagnostic trace, episode boundaries "
        "and recalculated success totals. Model selection preserves task/reset/trial through a local page reload. "
        "Camera output resolution and recorded rays are independent of the optional 1K/2K/4K source render.\n"
        "All model inputs are explicit in capture-spec.json; replace every capture when refreshing all trials. "
        "Training budgets are unequal. Recovery runs can include resumed updates, so their counters must not "
        "be multiplied by the current environment count to infer exact cumulative training steps.\n"
    )
    print(
        json.dumps(
            {
                "output": str(output.resolve()),
                "models": [m["id"] for m in models],
                "episodes": sum(len(m["manifest"]["cases"]) for m in models),
            }
        )
    )


def report(models: list[dict], date: str, snapshot_note: str) -> str:
    esc = html.escape
    columns = [
        ("training_success", "Normal termination"),
        ("timeout_any_success", "Ever success"),
        ("timeout_sustained_success", "Sustained ≥1 s"),
        ("timeout_final_success", "Success at 14 s"),
    ]

    def cells(group):
        n = group["episodes"]
        return "".join(f"<td>{group[key]} / {n}<small>{100 * group[key] / n:.1f}%</small></td>" for key, _ in columns)

    heads = "".join(f"<th>{label}</th>" for _, label in columns)
    summary = "".join(f"<tr><th>{esc(m['label'])}</th>{cells(m['comparison']['overall'])}</tr>" for m in models)
    unassembled = "".join(
        f"<tr><th>{esc(m['label'])}</th>{cells(m['comparison']['initially_unassembled'])}</tr>" for m in models
    )
    reset_rows = "".join(
        f"<tr><th>{esc(m['label'])}</th><td>{esc(reset)}</td>{cells(group)}</tr>"
        for reset in models[0]["comparison"]["by_reset"]
        for m in models
        for name, group in m["comparison"]["by_reset"].items()
        if name == reset
    )

    def run_url(model):
        acquisition = model["acquisition"]
        entity_project, run_id = acquisition["run"].rsplit("/", 1)
        return acquisition.get("url", f"https://wandb.ai/{entity_project}/runs/{run_id}")

    pins = "".join(
        f'<tr><th>{esc(m["label"])}</th><td><a href="{esc(run_url(m))}">{esc(m["acquisition"].get("display_name", m["acquisition"]["run"]))}</a></td><td>{m["checkpoint_iteration"]:,}</td><td>{m["train_envs_per_gpu"]:,} × {m["world_size"]}</td><td>{m["captured_at_utc"][:19]} UTC</td></tr>'  # noqa: E501
        for m in models
    )
    selected = urlencode(dict(model="uniform-scene", task="gear_mesh_medium", reset="start_grasped", idx=0))
    links = "".join(
        f'<a class="button" href="replay-index.html?{urlencode(dict(model=m["id"], task="gear_mesh_medium", reset="start_grasped", idx=0))}" target="_blank" rel="noopener">{esc(m["label"])}</a> '  # noqa: E501
        for m in models
    )
    downloads = "".join(
        f'<li>{esc(m["label"])}: <a href="{m["id"]}-evaluation.json">episode results</a>, <a href="{m["id"]}-traces.json.gz">per-step diagnostics</a>, <a href="{m["id"]}-acquisition.json">checkpoint pin</a>, <a href="{m["id"]}-env.yaml">environment</a>, <a href="{m["id"]}-agent.yaml">agent</a></li>'  # noqa: E501
        for m in models
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Alpha NIST: scene and wrist camera baselines</title>
<style>:root{{font:16px system-ui,sans-serif;color:#dce7ef;background:#101720}}body{{max-width:1280px;margin:auto;padding:36px 24px}}h1{{font-size:36px;line-height:1.15}}h2{{margin-top:42px}}p,li{{line-height:1.65;color:#b9c8d7}}a{{color:#83dfce}}.eyebrow{{color:#83dfce;letter-spacing:.12em;text-transform:uppercase;font-size:12px}}.lede{{font-size:20px;max-width:1000px}}.note{{border-left:3px solid #e6bd71;padding:12px 20px;background:#1d2935}}.button{{display:inline-block;padding:10px 14px;background:#253a48;border-radius:6px;margin:4px 0;text-decoration:none}}iframe{{width:100%;height:1400px;border:1px solid #344758;border-radius:10px;background:#101720}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:14px 12px;border-bottom:1px solid #344758;text-align:left;vertical-align:top}}thead{{color:#83dfce}}td small{{display:block;color:#9eafbf;margin-top:4px}}code{{font-size:13px;overflow-wrap:anywhere}}@media(max-width:700px){{body{{padding:20px 12px}}h1{{font-size:28px}}iframe{{height:1950px}}}}</style></head><body>
<div class="eyebrow">Dated report · {date}</div><h1>Alpha NIST: scene and wrist camera baselines</h1>
<p class="lede">Replay foveated scene, uniform scene, and uniform scene + wrist policies from the same saved assembly starts. Change model, task, reset and trial independently; the wrist baseline shows both policy cameras.</p>
<p class="note">These are progress snapshots at different training stages, not a matched-budget ranking. {esc(snapshot_note)} Each model has 360 episodes: 20 tasks, six reset categories, and three distinct starts per cell. Table-pick remains excluded.</p>
<h2>Interactive playback</h2><p>Drag the scene to inspect the robot. Policy cameras retain their recorded poses and projection. Playback continues for 14 seconds; enable “Stop at training termination” to see where the training episode would have ended. Switching models keeps the selected task, reset and trial.</p><p>{links}</p>
<iframe title="Three-model assembly replay" src="replay-index.html?{selected}" loading="lazy"></iframe>
<h2>Checkpoint snapshot</h2><div class="scroll"><table><thead><tr><th>Model</th><th>Training run</th><th>Checkpoint update</th><th>Envs/GPU × GPUs</th><th>Replay capture</th></tr></thead><tbody>{pins}</tbody></table></div>
<p>Checkpoint hashes and saved configurations are archived below. Recovery runs retain update counters from previous training, so the current environment count does not establish an exact cumulative training budget.</p>
<h2>What the policies see</h2><p>All policies use a frozen DINOv3 encoder at 128 × 128 per camera, learned CLS fusion plus ordered low-dimensional spatial features, a GRU, and a SimBa action head. PPO uses 32-step rollouts. The foveated policy learns camera gaze with the grasp-gated target→goal oracle loss. The uniform policies have fixed scene extrinsics and eight motor outputs; the wrist camera additionally follows the hand, with scene tokens followed by wrist tokens.</p>
<p>The uniform scene camera uses its separately approved pose and the Basler pinhole calibration, including the trained resize of the full rectangular sensor image to a square observation. The wrist camera uses its recorded hand-relative mount. This report reproduces those differences instead of imposing the foveated camera pose on the baselines.</p>
<p>Replay reconstructs the saved visual meshes with browser rasterization and the exact recorded pixel-to-ray lookup, camera pose and mask. The source render defaults to 2K, selectable between 1K and 4K, while each policy view stays 128 × 128. Lighting and edge filtering are simplified. Neither a simulator nor a Python/GPU server is required.</p>
<h2>Success under normal and timeout-only evaluation</h2><p>Normal termination scores success at the first original termination event. The remaining columns score the same trajectory while allowing it to continue: success at any time, consecutive successful samples spanning at least one second, and success at the 14-second horizon. Invalid solver states still hard-stop capture. These are paired outcomes per saved start, not repeated retries within a time budget; continued trajectories can include excessive contact and penetration, flagged in the viewer.</p>
<div class="scroll"><table><thead><tr><th>All starts</th>{heads}</tr></thead><tbody>{summary}</tbody></table></div>
<p>Some saved starts already satisfy the success test. The following table excludes those starts separately for each model:</p>
<div class="scroll"><table><thead><tr><th>Initially unassembled</th>{heads}</tr></thead><tbody>{unassembled}</tbody></table></div>
<details><summary>Breakdown by reset category</summary><div class="scroll"><table><thead><tr><th>Model</th><th>Reset</th>{heads}</tr></thead><tbody>{reset_rows}</tbody></table></div></details>
<h2>Evidence and refresh</h2><p>The build checks matching reset-bank hashes and selected slots, checkpoint hashes, complete episode grids, contiguous saved states, and recomputed success totals from per-step diagnostics. The original report and its recordings remain unchanged.</p><ul>{downloads}</ul><p><a href="comparison.json">Comparison metadata</a> · <a href="REFRESH.txt">Refresh procedure</a> · <a href="capture-spec.json">Capture inputs</a></p>
</body></html>"""  # noqa: E501


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.spec, args.output)


if __name__ == "__main__":
    main()
