# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validate and present recorded PPO episodes alongside frozen training evidence."""

from __future__ import annotations

import hashlib
import html
import json
import shutil
import subprocess
from pathlib import Path

RESET_LABELS = {
    "start_random": "Random start",
    "start_assembled": "Along the assembly path",
    "start_near_assembled": "Near the insertion entry",
    "grasped_near_goal": "Grasped near the goal",
    "start_grasped": "Grasped farther away",
    "start_near_grasped": "Loose or partial grasp",
}


def stage_playback(directory: Path, stage: Path, prefix: str, results: list[dict]) -> dict:
    """Check the checkpoint identity and media, then copy explicitly selected evidence."""
    evaluation = json.loads((directory / "evaluation.json").read_text())
    ppo = next(result for result in results if result["key"] == "ppo")
    if evaluation["run_id"] != ppo["selection"]["workflow"]:
        raise ValueError("Playback comes from a different PPO run")
    if evaluation["checkpoint_iteration"] > ppo["iteration"]:
        raise ValueError("Playback checkpoint is newer than the captured training evidence")
    if evaluation["gaze_mode"] != "learned_oracle" or not evaluation["deterministic_policy"]:
        raise ValueError("Expected deterministic motor and learned gaze actions")
    if hashlib.sha256((directory / "reset-bank.pt").read_bytes()).hexdigest() != evaluation["reset_bank_sha256"]:
        raise ValueError("Playback reset bank checksum mismatch")
    if hashlib.sha256((directory / "record_ppo_snapshot.py").read_bytes()).hexdigest() != evaluation["recorder_sha256"]:
        raise ValueError("Playback recorder checksum mismatch")
    names = ["evaluation.json", "reset-bank.pt", "agent.yaml", "record_ppo_snapshot.py"]
    videos = []
    identifiers = set()
    for case in evaluation["cases"]:
        stem = case["id"]
        if Path(stem).name != stem or stem in identifiers:
            raise ValueError("Invalid or duplicate playback case")
        identifiers.add(stem)
        if case["reset"] not in RESET_LABELS:
            raise ValueError("Unknown reset category")
        metadata = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_streams",
                    "-show_format",
                    "-of",
                    "json",
                    str(directory / (stem + ".mp4")),
                ],
                text=True,
                timeout=30,
            )
        )
        stream = next(s for s in metadata["streams"] if s["codec_type"] == "video")
        if stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p":
            raise ValueError("Video is not browser-compatible H.264 / yuv420p")
        if int(stream["nb_frames"]) != case["video_frames"]:
            raise ValueError("Video frame count differs from recorder")
        expected_frames = case["terminal_step"] + 1 + 12
        if case["outcome"] == "recording horizon":
            expected_frames += 1  # Final observation plus a labeled endpoint hold.
        if case["video_frames"] != expected_frames:
            raise ValueError("Video does not cover the complete first episode")
        videos.append(
            {
                "id": stem,
                "frames": int(stream["nb_frames"]),
                "duration": float(stream["duration"]),
                "codec": stream["codec_name"],
                "pixel_format": stream["pix_fmt"],
            }
        )
        names.extend(stem + suffix for suffix in (".mp4", "-poster.jpg", "-final.jpg", "-retina.png"))
    files = []
    for name in names:
        source = directory / name
        shutil.copy2(source, stage / (prefix + name))
        files.append(
            {"file": name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "bytes": source.stat().st_size}
        )
    manifest = {"checkpoint_iteration": evaluation["checkpoint_iteration"], "videos": videos, "files": files}
    (stage / (prefix + "media-manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    return evaluation


def render_playback(evaluation: dict, prefix: str) -> str:
    """Render all predetermined episodes, with successes and failures equally visible."""
    cases = evaluation["cases"]
    by_cell = {(case["variant"], case["reset"]): case for case in cases}
    successes = sum(case["outcome"] == "success" for case in cases)
    easy = [case for case in cases if case["reset"] == "start_assembled"]
    non_easy = [case for case in cases if case["reset"] != "start_assembled"]
    non_easy_successes = sum(case["outcome"] == "success" for case in non_easy)
    highlights = []
    for size in ("medium", "large"):
        case = by_cell.get(("gear_mesh_" + size, "start_grasped"))
        if case and case["outcome"] == "success":
            highlights.append(f"the {size} gear succeeds in {case['terminal_step'] * evaluation['step_dt']:.2f} s")
    highlight = (
        (
            "<p><strong>Transport examples:</strong> from the farther-away grasped start, "
            + " and ".join(highlights)
            + ". Random and loose-grasp starts remain difficult in these recorded cases.</p>"
        )
        if highlights
        else ""
    )

    def label(case: dict) -> str:
        outcome = {"success": "Success", "time_out": "Time limit", "oob": "Out of bounds"}.get(
            case["outcome"], case["outcome"]
        )
        return html.escape(outcome)

    rows, galleries = [], []
    for reset, title in RESET_LABELS.items():
        cells = []
        for size in ("small", "medium", "large"):
            case = by_cell.get(("gear_mesh_" + size, reset))
            cells.append(
                "<td>Unavailable</td>"
                if case is None
                else f'<td><a href="{prefix}{case["id"]}.mp4">{label(case)}</a> · {case["terminal_step"] * evaluation["step_dt"]:.2f} s</td>'  # noqa: E501
            )
        rows.append(f"<tr><th>{title}</th>{''.join(cells)}</tr>")
    for size in ("medium", "large", "small"):
        cards = []
        # Lead with transport cases; retain all categories and the first sampled start.
        for reset in (
            "grasped_near_goal",
            "start_grasped",
            "start_near_assembled",
            "start_near_grasped",
            "start_random",
            "start_assembled",
        ):
            case = by_cell.get(("gear_mesh_" + size, reset))
            if case is None:
                continue
            stem = prefix + case["id"]
            badge = "good" if case["outcome"] == "success" else "neutral"
            alignment = (
                f"Lateral error: {1000 * case['initial_xy_m']:.1f} → {1000 * case['terminal_xy_m']:.1f} mm. "
                if "terminal_xy_m" in case
                else ""
            )
            cards.append(
                '<article class="ppo-playback-card">'
                f'<div class="clip-heading"><h4>{RESET_LABELS[reset]}</h4><span class="badge {badge}">{label(case)} · '
                f"{case['terminal_step'] * evaluation['step_dt']:.2f} s</span></div>"
                f'<video controls playsinline preload="none" poster="{stem}-poster.jpg" '
                f'aria-label="PPO {size} gear, {RESET_LABELS[reset]}"><source src="{stem}.mp4" type="video/mp4"></video>'  # noqa: E501
                f'<p class="small">{alignment}<a href="{stem}.mp4">Download clip</a> · '
                f'<a href="{stem}-final.jpg">Terminal frame</a></p></article>'
            )
        galleries.append(
            f'<h3 style="margin:24px 0 14px">{size.title()} gear</h3><div class="gallery">{"".join(cards)}</div>'
        )
    return f'''
<div class="ppo-playback" data-video-count="{len(cases)}">
<style>.ppo-playback-card{{background:var(--paper);border:1px solid var(--line);border-radius:9px;overflow:hidden}}
.ppo-playback-card video{{width:100%;display:block;background:#111827}}.ppo-playback-card p{{padding:0 16px}}
.ppo-playback-card h4{{font-size:17px;line-height:1.4;margin:0}}</style>
<h3 style="margin-top:32px">PPO checkpoint {evaluation["checkpoint_iteration"]:,}: gear-mesh playback</h3>
<p>These {len(cases)} new clips replay the exact frozen reset bank and selected slots from the original report:
three gear sizes and six populated reset categories, one complete first episode per cell. The deterministic
actor controls both the robot and camera, starting with cleared GRU state and zero gaze offset. No teacher
motor actions or hard-coded camera tracking are used. The left image is an observer camera; the right is
the actual 128 × 128 foveated Warp policy retina, enlarged with nearest-neighbor sampling.</p>
<div class="callout"><strong>{successes} of {len(cases)} recorded episodes reached the task success condition.</strong>
Excluding the {len(easy)} easy assembly-path starts, {non_easy_successes} of {len(non_easy)} succeeded.
These fixed-start demonstrations are not a success-rate estimate. The table preserves every outcome;
the galleries lead with medium and large gears for transport inspection.</div>
<p>The overlay reports the current oracle target (piece or goal) and the executed camera's angular error.
The oracle target changes only after the grasp latch confirms bilateral contact; the camera itself follows
the policy's actions. Clips play at 25 Hz, with an additional 0.48 s endpoint hold.
No <code>start_pick</code> gear cell was populated in the original bank, so this snapshot does not test those starts.</p>
<div class="panel scroll"><table><thead><tr><th>Reset</th><th>Small gear</th><th>Medium gear</th><th>Large gear</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
{highlight}
{"".join(galleries)}
<details><summary>Playback provenance and reproduction</summary>
<p>Recorded {html.escape(evaluation["captured_at_utc"])}; checkpoint <code>model_{evaluation["checkpoint_iteration"]}.pt</code>
from <code>{html.escape(evaluation["run_id"])}</code>. Training telemetry has its own cutoff above.
Checkpoint SHA-256: <code>{evaluation["checkpoint_sha256"]}</code>.</p>
<p><a href="{prefix}evaluation.json">Episode measurements and gaze traces</a> ·
<a href="{prefix}media-manifest.json">Video validation and file hashes</a> ·
<a href="{prefix}reset-bank.pt">Exact reset bank</a> ·
<a href="{prefix}record_ppo_snapshot.py">Recorder</a> · <a href="{prefix}agent.yaml">Saved actor configuration</a>.</p>
<p>Use the refresh instructions below to download a later checkpoint and replay these same starts.
Physics determinism is not guaranteed. The original videos used goal-following BC; differences reflect
both training and the changed gaze objective, rather than a controlled algorithm-only comparison.</p>
</details></div>'''  # noqa: E501
