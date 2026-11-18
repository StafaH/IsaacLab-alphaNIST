# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Install a verified bundle into a fresh runtime; optionally launch training."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path


def install(bundle, runtime):
    manifest = json.loads((bundle / "manifest.json").read_text())
    identity = {key: value for key, value in manifest.items() if key != "bundle_id"}
    if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != manifest["bundle_id"]:
        raise ValueError("Invalid bundle manifest identity")
    for name, expected in manifest["sha256"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid bundle member: {name}")
        with (bundle / path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Bundle checksum mismatch: {name}")
    runtime.mkdir(parents=True, exist_ok=False)
    for archive_path in [bundle / "assets.tar.gz", *sorted((bundle / "sources").glob("*.tar.gz"))]:
        with tarfile.open(archive_path) as archive:
            archive.extractall(runtime, filter="data")
    uv = runtime / "uv"
    shutil.copy2(bundle / "uv", uv)
    uv.chmod(0o755)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "LD_LIBRARY_PATH")
        and not key.startswith(("UV_", "PIP_"))
    }
    env.update(
        UV_HTTP_TIMEOUT="180",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="8",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
    )

    def run(args):
        subprocess.run(list(map(str, args)), cwd=runtime, env=env, check=True)

    run([uv, "--no-config", "venv", "--python", "3.12.12", runtime / ".venv"])
    python = runtime / ".venv/bin/python"
    run(
        [
            uv,
            "--no-config",
            "pip",
            "install",
            "--python",
            python,
            "--no-deps",
            "--index",
            "https://download.pytorch.org/whl/cu130",
            "--index",
            "https://pypi.nvidia.com",
            "--index",
            "https://py.mujoco.org/",
            "--index-strategy",
            "unsafe-best-match",
            "-r",
            bundle / "requirements.txt",
            *sorted((bundle / "wheels").glob("*.whl")),
        ]
    )
    packages = sorted(
        path
        for path in (runtime / "IsaacLab/source").iterdir()
        if (path / "pyproject.toml").exists() and path.name != "isaaclab_mimic"
    )
    packages += [
        runtime / "IsaacLab/research",
        runtime / "Newton",
        runtime / "mujoco_warp",
        runtime / "rsl_rl",
        runtime / "fovi-dex/source/isaaceye",
    ]
    run(
        [
            uv,
            "--no-config",
            "pip",
            "install",
            "--python",
            python,
            "--no-deps",
            *[arg for path in packages for arg in ("-e", path)],
        ]
    )
    # Merge the verified bundle's older NIST assets with the current ground-plane
    # layout. Never mutate either extracted asset tree.
    asset_root = runtime / "assets"
    for source_root in manifest["asset_roots"]:
        source = runtime / source_root / "Isaac"
        if source.is_dir():
            shutil.copytree(source, asset_root / "Isaac", dirs_exist_ok=True)
    if not (asset_root / "Isaac/IsaacLab").is_dir():
        raise ValueError("The asset bundle does not contain the IsaacLab asset tree")
    env.update(
        VIRTUAL_ENV=str(runtime / ".venv"),
        PATH=f"{python.parent}:{env.get('PATH', '')}",
        ISAACSIM_ASSET_ROOT=str(asset_root),
    )
    (runtime / "runtime.json").write_text(
        json.dumps({"bundle": str(bundle), "manifest": manifest, "asset_root": env["ISAACSIM_ASSET_ROOT"]}, indent=2)
        + "\n"
    )
    run(
        [
            python,
            "-c",
            "from rsl_rl.algorithms import PPO; "
            "from isaaclab_tasks.contrib.nist.config.agents.ppo import NistOraclePPO; "
            "assert not hasattr(PPO, 'compute_auxiliary_loss'); print('Unmodified RSL-RL and IsaacLab adapter loaded')",
        ]
    )
    return python, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", default="127.0.0.1")
    args = parser.parse_args()
    bundle, runtime = args.bundle.resolve(), args.runtime.resolve()
    python, env = install(bundle, runtime)
    if args.job is None:
        print(f"Runtime ready: {python}. Set ISAACSIM_ASSET_ROOT from {runtime / 'runtime.json'}.")
        return
    if args.output is None:
        parser.error("--job requires --output")
    job = json.loads(args.job.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle / "manifest.json", args.output / "manifest.json")
    shutil.copy2(args.job, args.output / "job.json")
    env.update(
        WANDB_RUN_ID=os.environ.get("ALPHANIST_WORKFLOW_ID", job["name"]),
        WANDB_RESUME="allow",
        WANDB_DIR=str(args.output),
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
    )
    command = [
        python,
        "-m",
        "torch.distributed.run",
        f"--nnodes={job['nodes']}",
        f"--nproc_per_node={job['gpus_per_node']}",
        f"--node_rank={args.node_rank}",
        f"--master_addr={args.master_addr}",
        "--master_port=29400",
        "-m",
        "alpha_nist_tools.train",
        "--task",
        job.get("task", "IsaacEye-AlphaNIST-Foveated-Franka"),
        "--distributed",
        "--num_envs",
        str(job["envs_per_gpu"]),
        "--max_iterations",
        str(job["iterations"]),
        "--visualizer",
        "none",
        "--agent",
        f"rsl_rl_{'dagger' if job['recipe'] == 'bc' else 'ppo'}_cfg_entry_point",
        "env.observations.vision.tokens.params.reference=" + str(bundle / "dino"),
        "agent.save_interval=100",
        "agent.logger=wandb",
        "agent.wandb_project=fovi-alpha-nist",
        "agent.run_name=" + job["name"],
    ]
    curriculum = job["curriculum"]
    command += ["--sgs-kappa", str(curriculum["kappa"]), "--sgs-eps", str(curriculum["eps"])]
    checkpoint = job.get("checkpoint")
    if checkpoint:
        command += ["--checkpoint", str(bundle / checkpoint)]
    elif job["recipe"] == "bc":
        command += ["--checkpoint", str(bundle / "model_27000.pt")]
    with (args.output / "gpu-memory.csv").open("w") as memory:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
                "--loop-ms=1000",
            ],
            stdout=memory,
            env=env,
        )
        try:
            subprocess.run(list(map(str, command)), cwd=args.output, env=env, check=True)
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)


if __name__ == "__main__":
    main()
