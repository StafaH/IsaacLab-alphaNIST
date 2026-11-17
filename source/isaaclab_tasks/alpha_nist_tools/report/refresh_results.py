# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Capture the selected runs and append an immutable Alpha NIST report revision."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

from .playback_report import render_playback, stage_playback

HERE = Path(__file__).resolve().parent
PROJECT = Path.cwd()
OUTPUT = PROJECT / "logs/grasp-gated-report-refresh"
MEDIA = {"success": "Metrics/ResetSuccessRate", "probabilities": "Metrics/ResetProbs"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict | list) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def collect(manifest: dict, output: Path) -> dict:
    api = wandb.Api(timeout=60)
    capture = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "runs": []}
    for selected in manifest["runs"]:
        run = api.run(selected["path"])
        summary = run.summary_metrics
        cfg = run.config
        train, env = cfg["train_cfg"], cfg["env_cfg"]
        assert train["num_steps_per_env"] == selected["rollout_steps"]
        assert train["max_iterations"] == selected["budget_iterations"] - selected.get("resume_iteration", 0)
        assert env["scene"]["num_envs"] == selected["envs_per_gpu"]
        for field, config_field in (
            ("bptt_steps", "gradient_length"),
            ("epochs", "num_learning_epochs"),
            ("minibatches", "num_mini_batches"),
        ):
            if field in selected:
                assert train["algorithm"][config_field] == selected[field]
        observer = selected.get("vision_observer", "GraspGatedDinoTokens")
        assert env["observations"]["vision"]["tokens"]["func"].endswith(":" + observer)
        bound = int(summary["_step"]) + 1
        print(f"Capturing {selected['label']} through iteration {bound - 1}", flush=True)
        rows = list(run.scan_history(page_size=1000, min_step=0, max_step=bound))
        if not rows or any(row["_step"] >= bound for row in rows):
            raise ValueError(f"Missing or out-of-bound history for {run.id}")
        record = {
            "selection": selected,
            "url": run.url,
            "state": run.state,
            "created_at": run.created_at,
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "history_max_step_exclusive": bound,
            "summary": summary,
            "config": cfg,
            "history": rows,
            "images": {},
        }
        for name, key in MEDIA.items():
            if key not in summary:
                continue
            metadata = summary[key]
            remote = metadata["path"]
            if Path(remote).is_absolute() or ".." in Path(remote).parts:
                raise ValueError(f"Invalid W&B media path: {remote}")
            filename = f"{selected['key']}-{name}.png"
            with tempfile.TemporaryDirectory() as directory:
                handle = run.file(remote).download(root=directory, exist_ok=True)
                handle.close()
                source = Path(directory) / remote
                if digest(source) != metadata["sha256"]:
                    raise ValueError(f"Media checksum mismatch: {remote}")
                shutil.copy2(source, output / filename)
            match = re.search(r"_(\d+)_[a-f0-9]+\.png$", remote)
            if match is None:
                raise ValueError(f"Missing image iteration: {remote}")
            record["images"][name] = {"file": filename, "iteration": int(match[1]), "metadata": metadata}
        process = subprocess.run(
            ["osmo", "workflow", "query", selected["workflow"], "--format-type", "json"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        record["workflow"] = json.loads(process.stdout)
        capture["runs"].append(record)
    with gzip.open(output / "capture.json.gz", "wt") as stream:
        json.dump(capture, stream)
    return capture


def training_rows(record: dict) -> list[dict]:
    rows = sorted(
        (row for row in record["history"] if "Train/mean_reward" in row),
        key=lambda row: row["_step"],
    )
    steps = [row["_step"] for row in rows]
    if len(rows) < 2 or len(set(steps)) != len(steps):
        raise ValueError("Need at least two distinct training updates")
    if steps[-1] >= record["history_max_step_exclusive"]:
        raise ValueError("History exceeds the frozen capture cutoff")
    return rows


def summarize(record: dict) -> dict:
    rows = training_rows(record)
    first, last = rows[0], rows[-1]
    selected = record["selection"]
    steps_per_update = selected["gpus"] * selected["envs_per_gpu"] * selected["rollout_steps"]
    loss_keys = ["Loss/behavior"] if selected["key"] == "bc" else ["Loss/value", "Loss/surrogate", "Loss/entropy"]
    if selected.get("gaze_mode") == "learned_oracle":
        loss_keys += ["Loss/oracle", "Loss/oracle_valid"]
    nonfinite = [
        {"iteration": row["_step"], "key": key}
        for row in rows
        for key in loss_keys
        if key in row and not math.isfinite(row[key])
    ]
    # A recent window in actual elapsed time avoids comparing 100 one-step BC
    # updates against 100 much larger PPO rollouts.
    recent = [row for row in rows if row["_timestamp"] >= last["_timestamp"] - 600]
    grasp_key = grasp_metric(record)
    recent_gaze = [row[grasp_key] for row in recent if grasp_key in row]
    initial = [row for row in rows if row["_timestamp"] <= first["_timestamp"] + 600]
    cutoff_time = datetime.fromisoformat(record["captured_at_utc"]).timestamp()
    return {
        "key": selected["key"],
        "label": selected["label"],
        "url": record["url"],
        "state": record["state"],
        "workflow_state": record["workflow"]["status"],
        "iteration": last["_step"],
        "completed_updates": last["_step"] + 1,
        "environment_steps": (last["_step"] + 1) * steps_per_update,
        "training_hours": (last["_timestamp"] - first["_timestamp"]) / 3600,
        "history_rows": len(record["history"]),
        "training_rows": len(rows),
        "first_history_iteration": first["_step"],
        "history_bound_exclusive": record["history_max_step_exclusive"],
        "missing_training_updates": last["_step"] - first["_step"] + 1 - len(rows),
        "last_history_age_seconds": cutoff_time - last["_timestamp"],
        "nonfinite_losses": nonfinite,
        "latest_losses": {key: last[key] for key in loss_keys},
        "latest_reward": last["Train/mean_reward"],
        "recent_reward_median": median(row["Train/mean_reward"] for row in recent),
        "recent_fps_median": median(row["Perf/total_fps"] for row in recent),
        "recent_goal_fraction_median": median(recent_gaze) if recent_gaze else None,
        "recent_goal_fraction_samples": len(recent_gaze),
        "grasp_metric": grasp_key,
        "initial_reward_median": median(row["Train/mean_reward"] for row in initial),
        "initial_goal_fraction_median": optional_median(initial, grasp_key),
        "recent_gaze_error_deg": optional_median(recent, "Gaze/target_error_deg"),
        "recent_gaze_within_1deg": optional_median(recent, "Gaze/within_1deg"),
        "recent_training_rows": len(recent),
        "selection": selected,
        "images": record["images"],
    }


def grasp_metric(record: dict) -> str:
    """Use post-observation grasp occupancy for runs that learn camera gaze."""
    return (
        "Gaze/goal_target_fraction"
        if record["selection"].get("gaze_mode") == "learned_oracle"
        else "Fixation/goal_fraction"
    )


def optional_median(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if key in row]
    return median(values) if values else None


def draw_curve(ax, x: np.ndarray, y: np.ndarray, label: str, color: str) -> None:
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    ax.plot(x, y, color=color, alpha=0.18, linewidth=0.6)
    bins = np.linspace(x.min(), x.max() + 1e-12, min(161, len(x) + 1))
    indices = np.digitize(x, bins)
    centers, values = [], []
    for index in np.unique(indices):
        mask = indices == index
        centers.append(np.median(x[mask]))
        values.append(np.median(y[mask]))
    ax.plot(centers, values, color=color, linewidth=1.7, label=label)


def plot(capture: dict, output: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True)
    for record, color in zip(capture["runs"], ["#187f80", "#c5662b"], strict=True):
        rows = training_rows(record)
        sel = record["selection"]
        env_steps = (
            np.array([row["_step"] + 1 for row in rows])
            * sel["gpus"]
            * sel["envs_per_gpu"]
            * sel["rollout_steps"]
            / 1e9
        )
        hours = np.array([row["_timestamp"] - rows[0]["_timestamp"] for row in rows]) / 3600
        reward = np.array([row["Train/mean_reward"] for row in rows])
        draw_curve(axes[0, 0], env_steps, reward, sel["label"], color)
        draw_curve(axes[0, 1], hours, reward, sel["label"], color)
        grasp_key = grasp_metric(record)
        gaze_present = np.array([grasp_key in row for row in rows])
        if gaze_present.any():
            draw_curve(
                axes[1, 0],
                env_steps[gaze_present],
                np.array([row[grasp_key] for row in rows if grasp_key in row]),
                sel["label"],
                color,
            )
        draw_curve(axes[1, 1], hours, np.array([row["Perf/total_fps"] / 1000 for row in rows]), sel["label"], color)
        if sel["key"] == "bc":
            draw_curve(axes[2, 0], env_steps, np.array([row["Loss/behavior"] for row in rows]), "Action MSE", color)
        else:
            for key, shade in [("Loss/value", "#c5662b"), ("Loss/surrogate", "#76538c")]:
                draw_curve(
                    axes[2, 1], env_steps, np.array([row[key] for row in rows]), key.removeprefix("Loss/"), shade
                )
    labels = [
        ("Reward vs experience", "Environment steps (billions)", "Mean training episode reward"),
        ("Reward vs time", "Hours since first update", "Mean training episode reward"),
        ("Confirmed grasp", "Environment steps (billions)", "Fraction with grasp latch set"),
        ("Throughput", "Hours since first update", "Thousands of environment steps/s"),
        ("BC action loss", "Environment steps (billions)", "Behavior MSE"),
        ("PPO losses", "Environment steps (billions)", "Value / surrogate loss"),
    ]
    for ax, (title, xlabel, ylabel) in zip(axes.flat, labels, strict=True):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8)
    fig.savefig(output / "training-curves.png", dpi=160)
    fig.savefig(output / "training-curves.svg")
    plt.close(fig)
    if any(r["selection"].get("gaze_mode") == "learned_oracle" for r in capture["runs"]):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        for record, color in zip(capture["runs"], ["#187f80", "#c5662b"], strict=True):
            if record["selection"].get("gaze_mode") != "learned_oracle":
                continue
            for ax, key, title in zip(
                axes,
                ["Gaze/target_error_deg", "Gaze/within_1deg", "Loss/oracle"],
                ["Gaze angular error (degrees)", "Fraction within one degree", "Gaze oracle loss"],
            ):
                rows = [row for row in training_rows(record) if key in row]
                if rows:
                    draw_curve(
                        ax,
                        np.array([r["_step"] for r in rows]),
                        np.array([r[key] for r in rows]),
                        record["selection"]["label"],
                        color,
                    )
                    ax.legend(fontsize=8)
                ax.set(title=title, xlabel="Global PPO iteration")
                ax.grid(alpha=0.18)
        fig.savefig(output / "gaze-curves.png", dpi=160)
        plt.close(fig)


def format_number(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def render_section(
    capture: dict, results: list[dict], prefix: str, snapshot_id: str, playback: dict | None = None
) -> str:
    learned_bc = any(r["key"] == "bc" and r["selection"].get("gaze_mode") == "learned_oracle" for r in results)
    rows = []
    fields = [
        ("Run", lambda r: f'<a href="{html.escape(r["url"], quote=True)}">{html.escape(r["label"])}</a>'),
        ("W&B / Osmo state", lambda r: html.escape(r["state"] + " / " + r["workflow_state"])),
        (
            "GPUs × environments/GPU",
            lambda r: f"{r['selection']['gpus']} × {format_number(r['selection']['envs_per_gpu'])}",
        ),
        (
            "Rollout / budget",
            lambda r: (
                f"{r['selection']['rollout_steps']} steps / "
                f"{format_number(r['selection']['budget_iterations'])} updates"
            ),
        ),
        (
            "Logged iteration / completed updates",
            lambda r: f"{format_number(r['iteration'])} / {format_number(r['completed_updates'])}",
        ),
        ("Environment control steps", lambda r: format_number(r["environment_steps"])),
        ("Hours since first logged update", lambda r: f"{r['training_hours']:.2f}"),
        ("Recent reward, median", lambda r: f"{r['recent_reward_median']:.3f}"),
        ("Recent environment steps/s, median", lambda r: format_number(round(r["recent_fps_median"]))),
        (
            "Recent confirmed-grasp fraction, median",
            lambda r: (
                "Not logged in window"
                if r["recent_goal_fraction_median"] is None
                else f"{100 * r['recent_goal_fraction_median']:.1f} %"
            ),
        ),
        ("Nonfinite loss observations", lambda r: str(len(r["nonfinite_losses"]))),
    ]
    for label, getter in fields:
        rows.append("<tr><th>" + label + "</th>" + "".join("<td>" + getter(r) + "</td>" for r in results) + "</tr>")
    observations, figures = [], []
    for result in results:
        observations.append(
            f"{result['label']} has {format_number(result['training_rows'])} captured training rows; "
            f"the newest row was {result['last_history_age_seconds']:.0f} s old at capture, "
            f"with {result['missing_training_updates']} missing iterations inside the returned range. "
            f"The recent medians use up to the last ten minutes of available history. "
            f"Grasp occupancy was logged in {result['recent_goal_fraction_samples']} of "
            f"{result['recent_training_rows']} rows in that window; unlogged values are not filled."
        )
        selected = result["selection"]
        if selected.get("initialization") == "fresh_student":
            observations.append(
                f"{result['label']} starts with a newly initialized visual student and the frozen "
                "model_27000.pt state teacher; it does not resume the previous BC student."
            )
        if selected.get("resume_iteration"):
            observations.append(
                f"{result['label']} continues {selected['parent_workflow']} from checkpoint "
                f"{selected['resume_iteration'] - 1}; this capture begins at iteration "
                f"{result['first_history_iteration']}. Cumulative environment steps include the retained parent "
                "checkpoint's experience; the time axis covers this continuation only. "
                "The unsaved tail of the failed parent run is not carried forward. "
                "Motor/visual weights, normalizers and existing Adam moments were preserved; two gaze outputs "
                "were added, with a fixed learning rate of 0.0001 and gaze oracle weight 1."
            )
        for kind in MEDIA:
            if kind not in result["images"]:
                observations.append(f"{result['label']} has not yet logged the {kind} heatmap in this continuation.")
                continue
            image = result["images"][kind]
            title = f"{result['label']}: reset {kind}, iteration {format_number(image['iteration'])}"
            figures.append(
                '<div class="panel" style="margin-top:18px"><figure>'
                f'<img src="{prefix + image["file"]}" alt="{title}">'
                f"<figcaption>{title}</figcaption></figure></div>"
            )
    local = datetime.fromisoformat(capture["captured_at_utc"]).astimezone(ZoneInfo("America/Los_Angeles"))
    values = {
        "ID": snapshot_id,
        "DATE": local.strftime("%d %B %Y, %H:%M %Z"),
        "ROWS": "".join(rows),
        "CHART": prefix + "training-curves.png",
        "OBSERVATIONS": html.escape(" ".join(observations)),
        "HEATMAPS": "".join(figures),
        "CAPTURE": prefix + "capture.json.gz",
        "RESULTS": prefix + "results.json",
        "MANIFEST": prefix + "runs.json",
        "SCRIPT": prefix + "refresh_results.py",
        "README": prefix + "REFRESH.txt",
        "GAZE_CHART": "",
        "PLAYBACK": render_playback(playback, prefix + "playback-") if playback else "",
        "PROGRESS": "",
        "PLAYBACK_NOTE": "The checkpoint playback below is acquired separately from these training statistics."
        if playback
        else "No new checkpoint playback is implied by this telemetry refresh.",
        "DESCRIPTION": (
            "BC/DAgger learns robot actions from the frozen state/point-cloud teacher. "
            + (
                "BC learns camera actions with the same grasp-gated oracle loss as PPO. "
                "Both use 32-step recurrent training, five epochs and four minibatches. BC uses motor MSE "
                "without adding action penalties to its loss, and executes motor means with sampled gaze. "
                if learned_bc
                else "BC uses hard-coded grasp-gated fixation. "
            )
            + "PPO learns robot actions from reward with a privileged SimBa critic. "
            "Both retain the approved camera mount, 128 × 128 native Warp rendering, default foveation, "
            "frozen DINOv3 tokens, CLS plus ordered token projection, GRU/SimBa actor, and BF16 computation. "
            "The grasp latch selects the movable piece before grasp and its assembly goal afterward."
        ),
    }
    if any(r["selection"].get("gaze_mode") == "learned_oracle" for r in capture["runs"]):
        ppo = next(
            (r for r in results if r["key"] == "ppo" and r["selection"].get("gaze_mode") == "learned_oracle"), None
        )
        if ppo and all(
            ppo[k] is not None
            for k in (
                "initial_goal_fraction_median",
                "recent_goal_fraction_median",
                "recent_gaze_error_deg",
                "recent_gaze_within_1deg",
            )
        ):
            values["PROGRESS"] = (
                '<div class="callout"><strong>PPO is making progress.</strong> '
                f"Over {ppo['training_hours']:.2f} hours of the learned-gaze continuation, median training reward "
                f"rose from {ppo['initial_reward_median']:.2f} to {ppo['recent_reward_median']:.2f}, "
                f"and grasp-latch occupancy rose from {100 * ppo['initial_goal_fraction_median']:.1f} % "
                f"to {100 * ppo['recent_goal_fraction_median']:.1f} % "
                "(first versus last ten minutes). "
                f"Recent gaze error is {ppo['recent_gaze_error_deg']:.2f}°; "
                f"{100 * ppo['recent_gaze_within_1deg']:.1f} % of views are within 1° of the oracle target. "
                "These are medians of logged training aggregates, with stochastic actions and changing reset sampling. "
                "The grasp latch remains set until reset; its occupancy is not an episode success rate.</div>"
            )
        values["DESCRIPTION"] += (
            " Learned-gaze policies execute their own camera actions, supervised by the SO-101-style grasp-gated "
            "oracle loss. Oracle labels are excluded from actor and critic inputs. The confirmed-grasp "
            "fraction measures robot progress, not gaze accuracy; use the separate gaze plots below."
        )
        values["GAZE_CHART"] = (
            f'<div class="panel"><figure><img src="{prefix}gaze-curves.png" '
            'alt="Learned gaze angular error, one-degree accuracy and oracle loss">'
            "<figcaption>Gaze metrics cover each selected learned-gaze run. "
            + (
                "Both BC and PPO receive the same gaze loss.</figcaption></figure></div>"
                if learned_bc
                else "Hard-coded BC fixation has no learned gaze loss.</figcaption></figure></div>"
            )
        )
    section = (HERE / "followup.template.html").read_text()
    for key, value in values.items():
        section = section.replace("@@" + key + "@@", value)
    if "@@" in section:
        raise ValueError("Unfilled report template")
    return section


def append_section(report: str, section: str, snapshot_id: str) -> str:
    if f'id="{snapshot_id}"' in report:
        raise ValueError("This capture is already appended")
    if report.count("<footer>") != 1:
        raise ValueError("Expected one report footer as the append location")
    return report.replace("<footer>", section + "\n<footer>", 1)


def build_revision(
    site: Path,
    manifest: dict,
    output: Path,
    capture: dict,
    results: list[dict],
    publish: bool,
    playback_dir: Path | None = None,
) -> dict:
    collection_path = site / "collection.json"
    before = collection_path.read_bytes()
    collection = json.loads(before)
    entry = next(item for item in collection["articles"] if item["id"] == manifest["article_id"])
    article = site / "articles" / entry["id"]
    previous = article / "revisions" / entry["revision"] if "revision" in entry else article
    provenance = json.loads((previous / "provenance.json").read_text())
    for item in provenance["files"]:
        if digest(previous / "source" / item["file"]) != item["sha256"]:
            raise ValueError(f"Existing immutable source changed: {item['file']}")
    stage = output / "report-inputs"
    shutil.copytree(previous / "source", stage)
    snapshot_id = "grasp-gated-" + output.name
    prefix = snapshot_id + "-"
    evidence = [
        "capture.json.gz",
        "results.json",
        "training-curves.png",
        "training-curves.svg",
        "capture-provenance.json",
    ]
    evidence += [image["file"] for r in results for image in r["images"].values()]
    if (output / "gaze-curves.png").exists():
        evidence.append("gaze-curves.png")
    for name in evidence:
        shutil.copy2(output / name, stage / (prefix + name))
    for name in [
        "refresh_results.py",
        "playback_report.py",
        "download_checkpoint.py",
        "runs.json",
        "followup.template.html",
        "REFRESH.txt",
    ]:
        shutil.copy2(HERE / name, stage / (prefix + name))
    playback = stage_playback(playback_dir, stage, prefix + "playback-", results) if playback_dir else None
    section = render_section(capture, results, prefix, snapshot_id, playback)
    original = (stage / entry["report_file"]).read_text()
    (stage / entry["report_file"]).write_text(append_section(original, section, snapshot_id))
    entry.update(
        revision=snapshot_id,
        revision_note=(
            "Appends frozen, refreshable training results for the selected grasp-gated BC/DAgger and PPO runs. "
            "Earlier report text and videos remain historical. "
            + (
                "Adds deterministic PPO playback on the original frozen gear/reset starts."
                if playback
                else "No new held-out evaluation is claimed."
            )
        ),
        source_directory=os.path.relpath(stage, site.parent),
        files=sorted(p.name for p in stage.iterdir() if p.is_file()),
        generation=entry["generation"] + " Appended results use unsampled W&B histories with frozen bounds,"
        " verified curriculum images, and control-step/time axes.",
        reproduction=entry["reproduction"] + " For new telemetry, use the appended REFRESH.txt and refresh_results.py"
        " with the explicit runs.json selection.",
    )
    receipt = {
        "revision": snapshot_id,
        "preview": str(stage / entry["report_file"]),
        "published": publish,
        "site": str(site),
    }
    if publish:
        if collection_path.read_bytes() != before:
            raise RuntimeError("Collection changed during capture; retry from the current revision")
        write_json(collection_path, collection)
        try:
            subprocess.run(
                [sys.executable, str(site / "build_site.py"), "--snapshot", entry["id"]], check=True, timeout=300
            )
        except subprocess.CalledProcessError:
            collection_path.write_bytes(before)
            subprocess.run([sys.executable, str(site / "build_site.py")], check=True, timeout=300)
            raise
        receipt["article"] = str(article / "index.html")
    write_json(output / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--site", type=Path, required=True, help="Research-notes checkout containing collection.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--capture", type=Path, help="Rebuild using a previous capture and its adjacent media")
    parser.add_argument("--playback", type=Path, help="Append recorded PPO clips and their evaluation.json")
    parser.add_argument("--once-key", help="Do not repeat a successful scheduled publication")
    args = parser.parse_args()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ".refresh.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt_path = None
        if args.once_key:
            if not args.publish or re.fullmatch(r"[a-z0-9-]+", args.once_key) is None:
                raise ValueError("--once-key requires --publish and a lowercase slug")
            receipt_path = output_root / "receipts" / (args.once_key + ".json")
            if receipt_path.exists():
                print(receipt_path.read_text(), flush=True)
                return
        manifest = json.loads((HERE / "runs.json").read_text())
        site = args.site.resolve()
        output = output_root / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        output.mkdir()
        if args.capture:
            with gzip.open(args.capture, "rt") as stream:
                capture = json.load(stream)
            shutil.copy2(args.capture, output / "capture.json.gz")
            for record in capture["runs"]:
                for image in record["images"].values():
                    source = args.capture.parent / image["file"]
                    if digest(source) != image["metadata"]["sha256"]:
                        raise ValueError("Frozen image checksum mismatch")
                    shutil.copy2(source, output / image["file"])
        else:
            capture = collect(manifest, output)
        if [r["selection"] for r in capture["runs"]] != manifest["runs"]:
            raise ValueError("Capture does not match the selected runs")
        results = [summarize(record) for record in capture["runs"]]
        write_json(output / "results.json", results)
        plot(capture, output)
        write_json(
            output / "capture-provenance.json",
            {
                "captured_at_utc": capture["captured_at_utc"],
                "capture_sha256": digest(output / "capture.json.gz"),
                "source_hashes": {
                    name: digest(HERE / name)
                    for name in [
                        "refresh_results.py",
                        "playback_report.py",
                        "download_checkpoint.py",
                        "runs.json",
                        "followup.template.html",
                        "REFRESH.txt",
                    ]
                },
                "method": "W&B scan_history bounded by captured summary step;"
                " latest summary media SHA-256 verified; read-only Osmo query",
            },
        )
        receipt = build_revision(site, manifest, output, capture, results, args.publish, args.playback)
        if receipt_path:
            receipt_path.parent.mkdir(exist_ok=True)
            write_json(receipt_path, receipt)
        print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
