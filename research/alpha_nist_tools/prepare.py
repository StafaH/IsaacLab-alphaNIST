# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package the current IsaacLab research checkout and pinned sources with verified assets."""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision(repo):
    if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip():
        raise ValueError(f"Commit or stash changes before packaging {repo}")
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def archive_repository(repo, commit, name, destination):
    """Archive the recorded tree, replacing Git LFS pointers with verified local payloads."""
    command = ["git", "-C", str(repo), "archive", "--format=tar", f"--prefix={name}/", commit]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as source, tarfile.open(destination, "w:gz") as target:
                for member in source:
                    stream = source.extractfile(member) if member.isfile() else None
                    pointer = stream.read() if stream is not None and member.size < 1024 else None
                    if pointer is not None and pointer.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                        match = re.fullmatch(
                            rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n?",
                            pointer,
                        )
                        if match is None:
                            raise ValueError(f"Unsupported LFS pointer: {member.name}")
                        relative = Path(member.name).relative_to(name)
                        if ".." in relative.parts:
                            raise ValueError(f"Invalid archive member: {member.name}")
                        payload = Path(repo) / relative
                        expected_hash, expected_size = match.groups()
                        if payload.stat().st_size != int(expected_size) or digest(payload) != expected_hash.decode():
                            raise ValueError(f"LFS payload checksum mismatch: {member.name}")
                        member.size = int(expected_size)
                        with payload.open("rb") as actual:
                            target.addfile(member, actual)
                    else:
                        if pointer is not None:
                            stream = io.BytesIO(pointer)
                        target.addfile(member, stream)
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
        except BaseException:
            process.kill()
            process.wait()
            Path(destination).unlink(missing_ok=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    primary = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--runtime-bundle", type=Path, required=True, help="Verified legacy assets, DINO and teacher bundle"
    )
    parser.add_argument("--isaaclab", type=Path, default=primary)
    parser.add_argument("--fovi-dex", type=Path, default=primary.parent / "fovi-dex")
    parser.add_argument("--rsl-rl", type=Path, default=primary.parent / "rsl_rl")
    parser.add_argument("--newton", type=Path, default=primary.parent / "Newton")
    parser.add_argument("--mujoco-warp", type=Path, default=primary.parent / "mujoco_warp")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional visual-policy resume checkpoint")
    args = parser.parse_args()
    pins = json.loads(Path(__file__).with_name("revisions.json").read_text())
    repositories = {
        "IsaacLab": args.isaaclab.resolve(),
        "fovi-dex": args.fovi_dex.resolve(),
        "rsl_rl": args.rsl_rl.resolve(),
        "Newton": args.newton.resolve(),
        "mujoco_warp": args.mujoco_warp.resolve(),
    }
    commits = {name: revision(path) for name, path in repositories.items()}
    for name, pin in pins["repositories"].items():
        if commits[name] != pin["commit"]:
            raise ValueError(f"{name} is at {commits[name]}, expected {pin['commit']}")
    source_manifest = args.runtime_bundle / "manifest.json"
    if digest(source_manifest) != pins["runtime_bundle"]["manifest_sha256"]:
        raise ValueError("Runtime bundle differs from the validated asset bundle")
    # Export this checkout's resolved dependency closure, excluding packages built
    # from the source archives below and the verified Fovi wheel retained below.
    command = [
        "uv",
        "export",
        "--frozen",
        "--no-dev",
        "--extra",
        "alphanist-research",
        "--no-hashes",
        "--no-emit-local",
    ]
    for package in ("newton", "mujoco-warp", "rsl-rl-lib", "isaaceye", "fovi"):
        command += ["--no-emit-package", package]
    requirements = subprocess.check_output(command, cwd=args.isaaclab, text=True)
    original = json.loads(source_manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    retained_fovi = False
    for name, expected in original["sha256"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid bundle member: {name}")
        fovi_wheel = path.parent == Path("wheels") and path.name.startswith("fovi-") and path.suffix == ".whl"
        if (
            name not in ("assets.tar.gz", "uv", "model_27000.pt", "approved-camera-pose.json")
            and not name.startswith("dino/")
            and not fovi_wheel
        ):
            continue
        source = args.runtime_bundle / path
        if digest(source) != expected:
            raise ValueError(f"Runtime input checksum mismatch: {name}")
        destination = args.output / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        retained_fovi |= fovi_wheel
    if not retained_fovi:
        raise ValueError("The verified asset bundle must include its Fovi wheel")
    (args.output / "requirements.txt").write_text(requirements)
    if args.checkpoint:
        shutil.copy2(args.checkpoint, args.output / "resume.pt")
    sources = args.output / "sources"
    sources.mkdir()
    for name, repo in repositories.items():
        archive_repository(repo, commits[name], name, sources / f"{name}.tar.gz")
    manifest = {
        "schema": 2,
        "repositories": commits,
        "runtime_bundle": pins["runtime_bundle"],
        "asset_roots": pins["asset_roots"],
        "sha256": {
            str(path.relative_to(args.output)): digest(path)
            for path in sorted(args.output.rglob("*"))
            if path.is_file()
        },
    }
    manifest["bundle_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"bundle": str(args.output.resolve()), "bundle_id": manifest["bundle_id"]}, indent=2))


if __name__ == "__main__":
    main()
