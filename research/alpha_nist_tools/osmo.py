# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generate or submit a pinned single-node or two-node AlphaNIST workflow."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import yaml

from .tasks import DEFAULT_TASK, TASKS, validate_calibration, validate_recipe
from .train import DEFAULT_CURRICULUM

DEFAULT_IMAGE = "nvcr.io/nvidia/isaac-lab@sha256:1e795d3f10b50e97f93141a8eb1fa4d2c90a192c226a1bceecc5338ca87652f3"


def workflow_spec(job, input_url, output_url):
    bootstrap = Path(__file__).with_name("bootstrap.py").read_text()
    tasks = []
    for rank in range(job["nodes"]):
        tasks.append(
            {
                "name": f"trainer{rank}",
                "lead": rank == 0,
                "image": job["image"],
                "command": ["/isaac-sim/python.sh"],
                "args": [
                    "/tmp/alpha-nist-bootstrap.py",
                    "--bundle",
                    "{{input:0}}",
                    "--runtime",
                    "/tmp/alpha-nist-runtime",
                    "--job",
                    "/tmp/alpha-nist-job.json",
                    "--output",
                    "{{output}}/results",
                    "--node-rank",
                    str(rank),
                    "--master-addr",
                    "{{host:trainer0}}",
                ],
                "files": [
                    {"path": "/tmp/alpha-nist-bootstrap.py", "contents": bootstrap},
                    {"path": "/tmp/alpha-nist-job.json", "contents": json.dumps(job, indent=2)},
                ],
                "inputs": [{"url": input_url}],
                "outputs": [{"url": output_url + f"node{rank}/"}],
                "credentials": {"wandb-auth": {"WANDB_API_KEY": "wandb_pass"}},
                "environment": {
                    "ACCEPT_EULA": "Y",
                    "OMNI_KIT_ACCEPT_EULA": "YES",
                    "NVIDIA_DRIVER_CAPABILITIES": "all",
                    "PYTHONUNBUFFERED": "1",
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "NO_NUCLEUS": "Y",
                    "OMP_NUM_THREADS": "8",
                    "WANDB_ENTITY": job["wandb_entity"],
                    "ALPHANIST_WORKFLOW_ID": "{{workflow_id}}",
                },
            }
        )
    return {
        "workflow": {
            "name": job["name"],
            "resources": {
                "default": {
                    "gpu": job["gpus_per_node"],
                    "cpu": 14 * job["gpus_per_node"],
                    "memory": f"{96 * job['gpus_per_node']}Gi",
                    "storage": "192Gi",
                }
            },
            "groups": [{"name": "training", "tasks": tasks}],
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=("bc", "ppo"), required=True)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--storage-url", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--pool")
    parser.add_argument("--nodes", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--sgs-kappa", type=float, default=DEFAULT_CURRICULUM["kappa"])
    parser.add_argument("--sgs-eps", type=float, default=DEFAULT_CURRICULUM["eps"])
    parser.add_argument("--gpus-per-node", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--envs-per-gpu", type=int, default=1280)
    parser.add_argument("--iterations", type=int, default=15000, help="Additional updates when resuming")
    parser.add_argument("--resume", action="store_true", help="Load resume.pt included by prepare --checkpoint")
    parser.add_argument("--calibration", type=Path, help="selection.json from this bundle and recipe")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--wandb-entity", default="nvidia")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    try:
        validate_recipe(args.task, args.recipe)
    except ValueError as exc:
        parser.error(str(exc))
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,51}", args.name):
        parser.error("Use a lowercase workflow name of at most 52 letters, digits, or hyphens")
    if args.envs_per_gpu < 4 or args.envs_per_gpu % 4 or args.iterations < 1:
        parser.error("Environment count must be positive and divisible by four; iterations must be positive")
    if "@sha256:" not in args.image:
        parser.error("Pin the runtime image by digest")
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    if args.resume and "resume.pt" not in manifest["sha256"]:
        parser.error("prepare --checkpoint must include resume.pt in this bundle")
    calibration = None
    if args.calibration:
        calibration = json.loads(args.calibration.read_text())
        try:
            validate_calibration(
                calibration,
                task=args.task,
                recipe=args.recipe,
                bundle_id=manifest["bundle_id"],
                num_envs=args.envs_per_gpu,
                curriculum={"kappa": args.sgs_kappa, "eps": args.sgs_eps},
                checkpoint_sha256=(
                    manifest["sha256"]["resume.pt"]
                    if args.resume
                    else manifest["sha256"]["model_27000.pt"]
                    if args.recipe == "bc"
                    else None
                ),
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.submit and (args.pool is None or calibration is None):
        parser.error("Submission requires --pool and a matching --calibration; omit --submit to inspect a draft")
    job = {
        "curriculum": {"kappa": args.sgs_kappa, "eps": args.sgs_eps},
        "name": args.name,
        "recipe": args.recipe,
        "task": args.task,
        "nodes": args.nodes,
        "gpus_per_node": args.gpus_per_node,
        "envs_per_gpu": args.envs_per_gpu,
        "iterations": args.iterations,
        "image": args.image,
        "bundle_id": manifest["bundle_id"],
        "repositories": manifest["repositories"],
        "calibration": calibration,
        "wandb_entity": args.wandb_entity,
        "checkpoint": "resume.pt" if args.resume else None,
    }
    storage = args.storage_url.rstrip("/")
    upload_url = storage + "/bundles/" + manifest["bundle_id"] + "/"
    input_url = upload_url + args.bundle.resolve().name + "/"
    spec = workflow_spec(job, input_url, storage + "/results/{{workflow_id}}/")
    args.spec.parent.mkdir(parents=True, exist_ok=True)
    args.spec.write_text(yaml.safe_dump(spec, sort_keys=False))
    print(f"Wrote {args.spec}")
    if args.submit:
        subprocess.run(
            ["osmo", "data", "upload", upload_url, str(args.bundle.resolve()), "--processes", "2", "--threads", "4"],
            check=True,
        )
        subprocess.run(
            ["osmo", "workflow", "submit", str(args.spec), "--pool", args.pool, "--format-type", "json"], check=True
        )


if __name__ == "__main__":
    main()
