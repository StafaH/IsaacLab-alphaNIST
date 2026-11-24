# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import alpha_nist_tools.bootstrap as bootstrap
import pytest
from alpha_nist_tools.bootstrap import install
from alpha_nist_tools.osmo import workflow_spec
from alpha_nist_tools.prepare import archive_repository
from alpha_nist_tools.tasks import DEFAULT_TASK, UNIFORM_TASKS, validate_calibration, validate_recipe


def test_source_archive_contains_verified_lfs_payloads(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    payload = b"USD binary payload\x00" * 100
    asset = repo / "part.usd"
    asset.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{hashlib.sha256(payload).hexdigest()}\nsize {len(payload)}\n"
    )
    (repo / "README").write_text("source text")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "Record source tree",
        ],
        check=True,
    )
    asset.write_bytes(payload)
    output = tmp_path / "source.tar.gz"
    archive_repository(repo, "HEAD", "IsaacLab", output)
    with tarfile.open(output) as archive:
        assert archive.extractfile("IsaacLab/part.usd").read() == payload
        assert archive.extractfile("IsaacLab/README").read() == b"source text"
    asset.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="LFS payload checksum mismatch"):
        archive_repository(repo, "HEAD", "IsaacLab", output)
    assert not output.exists()


@pytest.mark.kitless
@pytest.mark.parametrize("module", ["train", "play", "tune", "report.record_ppo_snapshot"])
def test_research_commands_expose_help_without_launching_simulation(module):
    """Research entrypoints remain usable after task and renderer modules move."""
    result = subprocess.run(
        [sys.executable, "-m", f"alpha_nist_tools.{module}", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "WANDB_MODE": "offline"},
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_camera_calibration_cannot_be_reused_for_different_camera_task():
    calibration = dict(
        task=UNIFORM_TASKS[0],
        recipe="ppo",
        bundle_id="test",
        num_envs_per_gpu=100,
        target_bytes=45_000_000_000,
        validation=dict(success=True, peak_bytes=43_000_000_000),
    )
    validate_calibration(calibration, task=UNIFORM_TASKS[0], recipe="ppo", bundle_id="test", num_envs=100)
    for task in (DEFAULT_TASK, UNIFORM_TASKS[1]):
        with pytest.raises(ValueError, match="Calibration must match task"):
            validate_calibration(calibration, task=task, recipe="ppo", bundle_id="test", num_envs=100)
    with pytest.raises(ValueError, match="PPO only"):
        validate_recipe(UNIFORM_TASKS[1], "bc")


def test_corrupt_bundle_is_rejected_before_runtime_creation(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "requirements.txt").write_text("modified dependency\n")
    manifest = {"sha256": {"requirements.txt": "0" * 64}}
    manifest["bundle_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    runtime = tmp_path / "runtime"
    with pytest.raises(ValueError, match="checksum mismatch"):
        install(bundle, runtime)
    assert not runtime.exists()


def test_forced_episode_probe_cannot_authorize_training():
    calibration = dict(
        task=UNIFORM_TASKS[0],
        recipe="ppo",
        bundle_id="test",
        num_envs_per_gpu=1280,
        target_bytes=45_000_000_000,
        validation=dict(success=True, peak_bytes=40_000_000_000, episode_steps_override=24),
    )
    with pytest.raises(ValueError, match="Forced-episode stress probes"):
        validate_calibration(calibration, task=UNIFORM_TASKS[0], recipe="ppo", bundle_id="test", num_envs=1280)


@pytest.mark.parametrize("nodes", [1, 2])
def test_workflow_passes_same_recipe_and_distinct_ranks_to_bootstrap(nodes):
    job = {
        "name": "test-nist",
        "nodes": nodes,
        "gpus_per_node": 4,
        "recipe": "bc",
        "envs_per_gpu": 1280,
        "iterations": 15000,
        "image": "image@sha256:example",
        "wandb_entity": "test",
    }
    spec = workflow_spec(job, "swift://inputs/bundle/", "swift://outputs/{{workflow_id}}/")
    tasks = spec["workflow"]["groups"][0]["tasks"]
    assert len(tasks) == nodes
    assert [task["lead"] for task in tasks] == [True] + [False] * (nodes - 1)
    for rank, task in enumerate(tasks):
        arguments = task["args"]
        assert arguments[arguments.index("--node-rank") + 1] == str(rank)
        assert arguments[arguments.index("--master-addr") + 1] == "{{host:trainer0}}"
        stored = next(item for item in task["files"] if item["path"] == "/tmp/alpha-nist-job.json")
        assert json.loads(stored["contents"]) == job
        script = next(item for item in task["files"] if item["path"] == arguments[0])
        assert script["contents"] == Path(bootstrap.__file__).read_text()
        assert "node" + str(rank) in task["outputs"][0]["url"]


def test_submission_rejects_calibration_from_another_curriculum():
    calibration = dict(
        task=DEFAULT_TASK,
        recipe="ppo",
        bundle_id="test",
        num_envs_per_gpu=16,
        target_bytes=45_000_000_000,
        validation=dict(success=True, peak_bytes=10_000_000_000),
        curriculum=dict(kappa=1.0, eps=0.0001),
    )
    with pytest.raises(ValueError, match="SGS curriculum"):
        validate_calibration(
            calibration,
            task=DEFAULT_TASK,
            recipe="ppo",
            bundle_id="test",
            num_envs=16,
            curriculum=dict(kappa=0.25, eps=0.25),
        )


def test_research_curriculum_changes_existing_sampler_without_replacing_task():
    from alpha_nist_tools.train import configure_curriculum

    from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import FactoryFoveatedOracleEnvCfg

    cfg = FactoryFoveatedOracleEnvCfg()
    sampler = cfg.events.reset_strategies.params["sampling"]
    configure_curriculum(cfg, 0.25, 0.25)
    assert sampler.strategies[0].kappa == 0.25
    assert sampler.eps == 0.25
    with pytest.raises(ValueError, match="finite"):
        configure_curriculum(cfg, float("nan"), 0.25)


@pytest.mark.parametrize("recorded,requested", [(None, "resume-sha"), ("teacher-a", "teacher-b"), ("resume-sha", None)])
def test_submission_rejects_calibration_from_another_initialization(recorded, requested):
    calibration = dict(
        recipe="ppo",
        bundle_id="test",
        num_envs_per_gpu=16,
        target_bytes=45_000_000_000,
        validation=dict(success=True, peak_bytes=10_000_000_000, checkpoint_sha256=recorded),
    )
    with pytest.raises(ValueError, match="initialization checkpoint"):
        validate_calibration(
            calibration,
            task=DEFAULT_TASK,
            recipe="ppo",
            bundle_id="test",
            num_envs=16,
            checkpoint_sha256=requested,
        )
    validate_calibration(
        calibration,
        task=DEFAULT_TASK,
        recipe="ppo",
        bundle_id="test",
        num_envs=16,
        checkpoint_sha256=recorded,
    )
