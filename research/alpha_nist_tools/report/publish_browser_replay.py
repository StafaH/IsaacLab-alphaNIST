# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replace active Alpha NIST video galleries with a frozen standalone replay grid."""

import argparse
import base64
import gzip
import hashlib
import html
import itertools
import json
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from alpha_nist_tools.report.termination_audit import summarize

HERE = Path(__file__).resolve().parent
ARTICLE_ID = "2026-10-26-alpha-nist-foveated-dagger"
TITLE = "Alpha NIST: foveated DAgger and PPO"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text().removeprefix("window.REPLAY_MANIFEST = ").rstrip(";\n"))


def validate_capture(capture: Path) -> tuple[dict, dict, dict]:
    evaluation = json.loads((capture / "evaluation.json").read_text())
    manifest = read_manifest(capture / "browser/manifest.js")
    cases = evaluation["cases"]
    tasks = list(dict.fromkeys(c["variant"] for c in cases))
    resets = list(dict.fromkeys(c["reset"] for c in cases))
    expected = set(itertools.product(tasks, resets, range(3)))
    actual = {(c["variant"], c["reset"], c["trial"]) for c in cases}
    if (len(tasks), len(resets), len(cases)) != (20, 6, 360) or actual != expected:
        raise ValueError("Expected the complete 20-task, 6-reset, 3-trial grid")
    if evaluation["excluded_resets"] != ["start_pick"] or "start_pick" in resets:
        raise ValueError("Expected explicit table-pick exclusion")
    if manifest["checkpoint_iteration"] != evaluation["checkpoint_iteration"]:
        raise ValueError("Manifest checkpoint does not match evaluation")
    if digest(capture / "reset-bank.pt") != evaluation["reset_bank_sha256"]:
        raise ValueError("Reset bank checksum mismatch")
    if digest(capture / "record_ppo_snapshot.py") != evaluation["recorder_sha256"]:
        raise ValueError("Recorder checksum mismatch")
    if digest(capture / "termination_audit.py") != evaluation["termination_audit_sha256"]:
        raise ValueError("Termination audit checksum mismatch")
    if digest(capture / evaluation["trace_file"]) != evaluation["trace_sha256"]:
        raise ValueError("Trace checksum mismatch")
    if evaluation["episode_mode"] != "fixed" or evaluation["horizon_steps"] != 350:
        raise ValueError("Expected fixed-duration 350-step evaluation")
    traces = json.loads(gzip.decompress((capture / evaluation["trace_file"]).read_bytes()))
    scored = [{**case, "trace": traces[case["id"]]} for case in cases]
    if summarize(scored, step_dt=evaluation["step_dt"], horizon_steps=350) != evaluation["reset_comparison"]:
        raise ValueError("Stored success comparison differs from per-step diagnostics")
    for original, recalculated in zip(cases, scored):
        if original["scores"] != recalculated["scores"]:
            raise ValueError(f"Incorrect per-case scores: {original['id']}")
        trace = traces[original["id"]]
        if [row["step"] for row in trace] != list(range(1, original["capture_end_step"] + 1)):
            raise ValueError("Missing diagnostic time steps")
        if next(row for row in trace if row["reasons"]) != original["first_training_termination"]:
            raise ValueError("First termination does not match original flags")
    by_id = {c["id"]: c for c in cases}
    if len(by_id) != 360 or {c["id"] for c in manifest["cases"]} != set(by_id):
        raise ValueError("Manifest episode identities differ from evaluation")
    for task, reset in itertools.product(tasks, resets):
        slots = {c["slot"] for c in cases if c["variant"] == task and c["reset"] == reset}
        if len(slots) != 3:
            raise ValueError(f"Repeated initial state: {task}/{reset}")
    frames = 0
    for info in manifest["cases"]:
        case = by_id[info["id"]]
        event = case["first_training_termination"]
        if not 1 <= event["step"] <= case["capture_end_step"] or not event["reasons"]:
            raise ValueError("Invalid training-termination annotation")
        if info["first_training_termination"] != event or info["scores"] != case["scores"]:
            raise ValueError("Manifest termination or score mismatch")
        for key in ("variant", "reset", "trial", "outcome"):
            if info[key] != case[key]:
                raise ValueError(f"Episode metadata mismatch: {info['id']} {key}")
        packet = capture / "browser/episodes" / (info["id"] + ".js")
        encoded = packet.read_text().split(" = '")[-1].split("'")[0]
        raw = gzip.decompress(base64.b64decode(encoded))
        header_size = struct.unpack_from("<I", raw)[0]
        header = json.loads(raw[4 : 4 + header_size])
        arrays = header["arrays"]
        steps = arrays["steps"]
        values = struct.unpack_from(f"<{steps['shape'][0]}I", raw, 4 + header_size + steps["offset"])
        if values != tuple(range(case["terminal_step"] + 1)):
            raise ValueError(f"Missing states or incorrect terminal boundary: {info['id']}")
        if len(values) != info["frames"] or info["frames"] != case["replay_frames"]:
            raise ValueError(f"Frame count mismatch: {info['id']}")
        if arrays["camera"]["shape"] != [len(values), 7]:
            raise ValueError("Invalid camera pose dimensions")
        if arrays["bodies"]["shape"] != [len(values), info["body_count"], 7]:
            raise ValueError("Invalid body pose dimensions")
        frames += len(values)
    audit = dict(
        episodes=len(cases),
        tasks=tasks,
        resets=resets,
        trials=[0, 1, 2],
        distinct_slots_per_cell=3,
        frames=frames,
        contiguous_steps=True,
        terminal_before_autoreset=True,
        checkpoint_sha256=evaluation["checkpoint_sha256"],
    )
    return evaluation, manifest, audit


def outcome_table(cases: list[dict], tasks: list[str], resets: list[str]) -> str:
    headings = "".join(f"<th>{html.escape(reset.replace('_', ' '))}</th>" for reset in resets)
    rows = []
    for task in tasks:
        cells = []
        for reset in resets:
            group = [c for c in cases if c["variant"] == task and c["reset"] == reset]
            count = sum(c["scores"]["training_success"] for c in group)
            later = sum(c["scores"]["timeout_any_success"] for c in group)
            held = sum(c["scores"]["timeout_sustained_success"] for c in group)
            url = "replay-index.html?" + urlencode(dict(task=task, reset=reset, idx=0))
            label = "; ".join(f"idx {c['trial']}: {c['outcome']}" for c in group)
            cells.append(
                f'<td><a href="{html.escape(url)}" target="_blank" rel="noopener" title="{html.escape(label)}">{count} / {later} / {held}</a></td>'  # noqa: E501
            )
        rows.append(f"<tr><th>{html.escape(task)}</th>{''.join(cells)}</tr>")
    return f"<table><thead><tr><th>Task</th>{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def comparison_table(comparison: dict) -> str:
    metrics = [
        ("training_success", "Normal resets"),
        ("timeout_any_success", "Timeout: ever success"),
        ("timeout_sustained_success", "Timeout: sustained ≥1 s"),
        ("timeout_final_success", "Success at 14 s"),
        ("recovered_after_training_failure", "Recovered after training failure"),
    ]
    rows = []
    for label, group in [
        ("All starts", comparison["overall"]),
        ("Initially unassembled", comparison["initially_unassembled"]),
        *[(k.replace("_", " "), v) for k, v in comparison["by_reset"].items()],
    ]:
        n = group["episodes"]
        cells = "".join(
            f"<td>{group[key]}/{n} ({100 * group[key] / n:.1f} %)</td>" if n else "<td>—</td>" for key, _ in metrics
        )
        rows.append(f"<tr><th>{html.escape(label)}</th>{cells}</tr>")
    headings = "".join(f"<th>{label}</th>" for _, label in metrics)
    return (
        f"<table><thead><tr><th>Initial-state group</th>{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def render_report(original: str, evaluation: dict, audit: dict, storage: dict) -> str:
    soup = BeautifulSoup(original, "html.parser")
    previous_replay = soup.find(id="browser-replay")
    if soup.find(id="current-comparison"):
        if previous_replay is None:
            raise ValueError("The current comparison is missing its PPO replay section")
        previous_replay.replace_with(BeautifulSoup(render_replay_section(evaluation, audit, storage), "html.parser"))
        for label in soup.select("[data-replay-iteration]"):
            label.string = str(evaluation["checkpoint_iteration"])
        return str(soup)
    if previous_replay:
        previous_replay.decompose()
    else:
        # Keep the historical evidence and its interpretation; remove only the active media galleries.
        bc = soup.find(id="videos")
        bc["id"] = "bc-playback-history"
        bc.h2.string = "Historical BC checkpoint 22 400: gear-mesh outcomes"
        for node in bc.select(".gallery, .filters"):
            node.decompose()
        ppo = soup.select_one(".ppo-playback")
        ppo.attrs.pop("data-video-count", None)
        for gallery in ppo.select(".gallery"):
            heading = gallery.find_previous_sibling("h3")
            if heading:
                heading.decompose()
            gallery.decompose()
        ppo.h3.string = "Historical PPO checkpoint 1 200: gear-mesh outcomes"
        for anchor in soup.select('a[href$=".mp4"]'):
            anchor.unwrap()
        for node in (bc, ppo):
            archive = soup.new_tag("p")
            archive.append(
                "This section preserves an earlier checkpoint's measurements. Its rendered videos are in the "
            )
            link = soup.new_tag("a", href="historical-media.html")
            link.string = "archived report"
            archive.append(link)
            archive.append(". The interactive viewer above uses the separately labeled newer PPO checkpoint.")
            node.insert(1, archive)
        # The former clip filter references video elements that have been removed.
        for script in soup.find_all("script"):
            if "data-filter" in script.get_text():
                script.decompose()
        for text in list(soup.find_all(string=True)):
            if text.parent.name in ("style", "script"):
                continue
            updated = str(text).replace("These 18 new clips", "These 18 archived clips")
            updated = updated.replace(
                "the galleries lead with medium and large gears for transport inspection.",
                "the archived galleries include medium and large gears for transport inspection.",
            )
            updated = updated.replace("checkpoint videos above remain", "archived checkpoint videos remain")
            if updated != text:
                text.replace_with(updated)
    soup.title.string = TITLE + " — 26 October 2026"
    soup.h1.string = TITLE
    soup.select_one(".lead").string = (
        "A dated record of the selected camera, recurrent DINO policy, and BC/PPO training. "
        "The current browser replay spans every assembly task with learned grasp-gated gaze. "
        "The original BC recipe and earlier training measurements remain labeled historical snapshots below."
    )
    header_links = soup.select("header .links a")
    header_links[0].string = "Original BC W&B run"
    header_links[1].string = "Original BC Osmo workflow"
    header_links[2].string = "Original BC playback measurements"
    nav = soup.find("nav")
    nav.clear()
    for target, label in (
        ("browser-replay", "Interactive PPO replay"),
        ("camera", "Selected camera"),
        ("bc-playback-history", "Historical BC"),
        ("learning", "Training snapshot"),
        ("recipe", "Recipe"),
        ("reproduce", "Reproduce"),
    ):
        a = soup.new_tag("a", href="#" + target)
        a.string = label
        nav.append(a)
    stats = soup.select(".stats .stat")
    stats[1].span.string = "Historical BC playback checkpoint"
    stats[3].strong.string = "360 replays"
    stats[3].span.string = "20 tasks · 6 resets · 3 distinct starts"
    soup.find(id="camera").h2.string = "The selected camera view · original BC snapshot"
    soup.footer.string = (
        "Report dated 26 October 2026 (America/Los_Angeles). Each acquisition is labeled separately. "
        "Current episodes replay in the browser; the original videos remain in the immutable report archive."
    )
    soup.find(id="camera").insert_before(
        BeautifulSoup(render_replay_section(evaluation, audit, storage), "html.parser")
    )
    if soup.find("video"):
        raise ValueError("An active video gallery remains")
    return str(soup)


def render_replay_section(evaluation: dict, audit: dict, storage: dict) -> str:
    counts = Counter(c["outcome"] for c in evaluation["cases"])
    date = datetime.fromisoformat(evaluation["captured_at_utc"]).astimezone(ZoneInfo("America/Los_Angeles"))
    values = dict(
        RECOVERY_NOTE=recovery_note(evaluation["cases"]),
        TERMINATION_NOTE=termination_note(evaluation["cases"]),
        RESET_COMPARISON=comparison_table(evaluation["reset_comparison"]),
        CAPTURE_DATE=date.strftime("%d %B %Y, %H:%M %Z"),
        EPISODES=str(audit["episodes"]),
        ITERATION=str(evaluation["checkpoint_iteration"]),
        OUTCOMES="; ".join(f"{count} {name.replace('_', ' ')}" for name, count in counts.items()),
        OUTCOME_TABLE=outcome_table(evaluation["cases"], audit["tasks"], audit["resets"]),
        EPISODE_MB=f"{storage['episode_bytes'] / 1e6:.2f}",
        TOTAL_MB=f"{storage['total_bytes'] / 1e6:.2f}",
        FRAMES=f"{audit['frames']:,}".replace(",", " "),
        RUN_ID=html.escape(evaluation["run_id"]),
        CAPTURE_UTC=html.escape(evaluation["captured_at_utc"]),
        CHECKPOINT_SHA=evaluation["checkpoint_sha256"],
    )
    section = (HERE / "browser-replay.template.html").read_text()
    for name, value in values.items():
        section = section.replace("__" + name + "__", value)
    if re.search(r"__[A-Z_]+__", section):
        raise ValueError("Unexpanded report template variable")
    return section


def recovery_note(cases):
    recovered = [c for c in cases if c["scores"]["recovered_after_training_failure"]]
    contact = sum(
        c.get("first_excessive_contact_step", float("inf")) <= c["scores"]["first_success_step"] for c in recovered
    )

    hard = sum(c["scores"]["solver_hard_stop"] for c in cases)
    return (
        f"Continuation recovered {len(recovered)} initially failed trials; {contact} reached success only after excessive "  # noqa: E501
        f"assembly contact. Those recoveries may involve penetration and should not be interpreted as clean insertions. "  # noqa: E501
        f"{len(recovered) - contact} recovered without a prior excessive-contact event. Solver hard stops: {hard}."
    )


def termination_note(cases):
    events = [c["first_training_termination"] for c in cases]
    overspeed = [event for event in events if "abnormal" in event["reasons"]]
    joints = Counter(event["worst_joint"] for event in overspeed)
    if not overspeed:
        return "No joint-speed termination occurred in this acquisition."
    speeds = [event["worst_joint_speed_rad_s"] for event in overspeed]
    limits = sorted({event["worst_joint_limit_rad_s"] for event in overspeed})
    return (
        f"Overspeed at the first training boundary: {len(overspeed)} trials. "
        + "; ".join(f"{joint}: {count}" for joint, count in joints.items())
        + f". Measured speed range {min(speeds):.2f}–{max(speeds):.2f} rad/s "
        f"(median {statistics.median(speeds):.2f}); corresponding soft limits "
        + ", ".join(f"{limit:.2f}" for limit in limits)
        + " rad/s. Every termination is checked after each 40 ms control step, with no grace period."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New staging directory; never overwritten")
    parser.add_argument("--site", type=Path, required=True, help="Research notes checkout to update locally")
    parser.add_argument("--publish", action="store_true", help="Select the new local immutable revision; does not push")
    args = parser.parse_args()
    capture, output, site = args.capture.resolve(), args.output.resolve(), args.site.resolve()
    evaluation, manifest, audit = validate_capture(capture)
    validation = json.loads(args.validation.read_text())
    if validation["cases"] != audit["episodes"] or validation["errors"] or validation["network"]:
        raise ValueError("Browser validation did not pass for the full grid")
    collection_path = site / "collection.json"
    before = collection_path.read_bytes()
    collection = json.loads(before)
    entry = next(item for item in collection["articles"] if item["id"] == ARTICLE_ID)
    article = site / "articles" / ARTICLE_ID
    previous = article / "revisions" / entry["revision"]
    for record in json.loads((previous / "provenance.json").read_text())["files"]:
        if digest(previous / "source" / record["file"]) != record["sha256"]:
            raise ValueError(f"Existing immutable source changed: {record['file']}")
    output.mkdir(parents=True, exist_ok=False)
    stage = output / "report-inputs"
    stage.mkdir()
    for source in (previous / "source").iterdir():
        if source.suffix != ".mp4" and source.name != "original-report.zip" and not source.name.startswith("replay-"):
            shutil.copy2(source, stage / source.name)
    if not (stage / "historical-media.html").exists():
        archive_url = f"../../{entry['revision']}/source/report.html"
        (stage / "historical-media.html").write_text(
            '<!doctype html><meta charset="utf-8"><title>Archived Alpha NIST videos</title>'
            "<h1>Earlier report and rendered videos</h1><p>"
            f'<a href="{archive_url}">Open the immutable report with all original BC and PPO videos</a>.</p>'
        )
    bundle = capture / "browser"
    for name in ("app.js", "scene.js"):
        shutil.copy2(bundle / name, stage / ("replay-" + name))
    for case in manifest["cases"]:
        filename = "replay-episode-" + case["id"] + ".js"
        shutil.copy2(bundle / "episodes" / (case["id"] + ".js"), stage / filename)
        case["episode_file"] = filename
    manifest["scene_file"] = "replay-scene.js"
    (stage / "replay-manifest.js").write_text("window.REPLAY_MANIFEST = " + json.dumps(manifest) + ";\n")
    viewer = (bundle / "index.html").read_text()
    for name in ("app.js", "scene.js", "manifest.js"):
        viewer = viewer.replace(f'src="{name}"', f'src="replay-{name}"')
    (stage / "replay-index.html").write_text(viewer)
    for name in (
        "evaluation.json",
        "record_ppo_snapshot.py",
        "termination_audit.py",
        "reset-comparison.json",
        "traces.json.gz",
        "reset-bank.pt",
        "agent.yaml",
    ):
        shutil.copy2(capture / name, stage / ("replay-" + name))
    assets = HERE.parent
    for source, name in (
        (assets / "browser_replay.py", "browser_replay.py"),
        (assets / "browser_replay_assets/app.src.js", "app.src.js"),
        (assets / "browser_replay_assets/THIRD_PARTY_LICENSES.txt", "THIRD_PARTY_LICENSES.txt"),
        (HERE / "publish_browser_replay.py", "publish_browser_replay.py"),
        (HERE / "browser-replay.template.html", "browser-replay.template.html"),
        (HERE / "BROWSER-REFRESH.txt", "REFRESH.txt"),
    ):
        shutil.copy2(source, stage / ("replay-" + name))
    shutil.copy2(args.validation, stage / "replay-validation.json")
    write_json(stage / "replay-audit.json", audit)
    replay_files = [
        stage / ("replay-" + name)
        for name in ("index.html", "app.js", "manifest.js", "scene.js", "THIRD_PARTY_LICENSES.txt")
    ]
    replay_files += list(stage.glob("replay-episode-*.js"))
    storage = dict(
        episode_bytes=sum(f.stat().st_size for f in stage.glob("replay-episode-*.js")),
        total_bytes=sum(f.stat().st_size for f in replay_files),
        frames=audit["frames"],
        files={f.name: f.stat().st_size for f in replay_files},
    )
    write_json(stage / "replay-storage.json", storage)
    report_path = stage / entry["report_file"]
    original = report_path.read_text()
    current_layout = BeautifulSoup(original, "html.parser").find(id="current-comparison") is not None
    report_path.write_text(render_report(original, evaluation, audit, storage))
    revision = "browser-replay-" + output.name
    entry.update(
        title=entry["title"] if current_layout else TITLE,
        summary=entry["summary"]
        if current_layout
        else "Selected camera, recurrent DINO BC/PPO recipes, frozen training results, and standalone PPO playback: 20 tasks, 6 reset types, 3 distinct trials each. Interactive scene and foveated observation, with a 2K source render by default.",  # noqa: E501
        revision=revision,
        revision_note="Replaces active rendered-video galleries with 360 standalone browser episodes from PPO checkpoint "  # noqa: E501
        + str(evaluation["checkpoint_iteration"])
        + ". Fixed-duration 14-second episodes retain training-termination markers, paired reset-protocol success statistics, and invalid-solver hard stops. Table-pick excluded; prior immutable snapshots preserved.",  # noqa: E501
        source_directory=os.path.relpath(stage, site.parent),
        files=sorted(p.name for p in stage.iterdir() if p.is_file()),
        generation="Historical BC/PPO training evidence is preserved from earlier immutable revisions. The current browser grid uses the original frozen reset bank, first three accepted slots per task/reset cell, deterministic PPO motor and learned gaze actions, and cleared GRU state. Recorded visual transforms, executed camera poses, exact retinal direction lookup and masks reconstruct simplified WebGL images. Fixed-duration episodes continue after ordinary training termination, recording all flags and diagnostics; invalid solver state remains a hard stop. Paired per-start scores compare the normal first termination and timeout-only trajectory; table-pick is explicitly excluded.",  # noqa: E501
        reproduction="Open replay-index.html with its adjacent replay JavaScript files, directly or from a static HTTP server. No simulator or rendering server is required. replay-REFRESH.txt documents recapture and local revision publication; replay-evaluation.json records checkpoint and reset-bank hashes. Historical videos and reproduction files remain reachable through historical-media.html. Rebuilding the site does not recapture simulation or training telemetry.",  # noqa: E501
    )
    if args.publish:
        if collection_path.read_bytes() != before:
            raise RuntimeError("Collection changed during preparation; retry from current revision")
        write_json(collection_path, collection)
        try:
            subprocess.run(
                [sys.executable, str(site / "build_site.py"), "--snapshot", ARTICLE_ID], check=True, timeout=300
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            collection_path.write_bytes(before)
            subprocess.run([sys.executable, str(site / "build_site.py")], check=True, timeout=300)
            raise
    receipt = dict(
        revision=revision,
        stage=str(stage),
        local_published=args.publish,
        article=str(article / "index.html"),
        audit=audit,
        storage=storage["total_bytes"],
    )
    write_json(output / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
