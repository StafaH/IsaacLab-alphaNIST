# Foveated AlphaNIST research

This repository is the primary AlphaNIST research workspace. IsaacEye's reusable sensors,
fixation helpers and DINO/fusion code remain in **fovi-dex**. AlphaNIST task
configs, policies and backend adapters live in
`source/isaaclab_tasks/isaaclab_tasks/contrib/nist/foveated`. Newton and MuJoCo Warp remain
separate dependencies. The `alphanist` extra installs IsaacEye from that repository's
standalone `source/isaaceye` package, without installing the unrelated Dex task stack.

## Install

Authenticate Git for the private GitHub repositories and NVIDIA GitLab, then run:

```bash
uv sync --extra alphanist --extra wandb
```

The `alphanist` and `isaacsim` extras cannot be combined: the native DINO recipe
and the optional Kit runtime require incompatible dependency versions.

The source pins in `pyproject.toml` and `uv.lock` select the reviewed stack.
IsaacEye is pinned to the migration that removes its AlphaNIST package and task
entrypoint. IsaacLab owns the existing `IsaacEye-AlphaNIST-*` task IDs; there is
one registration owner and no task-name migration is required. Other fovi-dex tasks
retain their implementations, shared dependencies and runtime setup. Advance the
IsaacEye pin to the accepted upstream revision after human merge.

The task-specific native renderer and recurrent PPO/DAgger adapters live here,
so fovi-dex does not need a second IsaacLab compatibility path. The validated
AlphaNIST runtime is native Warp; historical AlphaNIST OVRTX preview/export adapters
are not part of this migration. Other tasks' RTX/OVRTX implementations stay in fovi-dex.

Provide an Isaac Sim asset root through `ISAACSIM_ASSET_ROOT`, and a local DINOv3
bundle through `ALPHANIST_DINO`. Retain the original state teacher as
`ALPHANIST_TEACHER` when starting BC/DAgger. These assets and weights are external
inputs; do not commit them. DINO must be the complete Fovi model bundle (including
`source.json`, configuration, weights and matching provenance), not a generic
DINOv3 checkpoint. Acquire the tested bundle with existing Osmo credentials:

```bash
osmo data download \
  swift://pdx.s8k.io/AUTH_team-osmo/datasets/fovi-alpha-nist/bundles/f01fd23e0dcea6080052814d52a7e36736cb897e0baf152c56da17541ddb8848/bundle/ \
  artifacts/legacy-runtime
export ALPHANIST_DINO="$PWD/artifacts/legacy-runtime/dino"
export ALPHANIST_TEACHER="$PWD/artifacts/legacy-runtime/model_27000.pt"
```

For an existing asset/dependency bundle, the research
packaging tools described below retain its verified assets and Fovi wheel.

## Train, resume and compare

The module launcher registers the local AlphaNIST tasks before resolving CLI
configuration. The default task is `IsaacEye-AlphaNIST-Foveated-Franka`.

```bash
# PPO learns motor actions from rewards and gaze from oracle supervision.
uv run --extra alphanist python -m isaaclab_tasks.contrib.nist.foveated.train \
  --num_envs 16 --max_iterations 2 --visualizer none --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"

# BC/DAgger learns motor actions from a frozen privileged teacher.
uv run --extra alphanist python -m isaaclab_tasks.contrib.nist.foveated.train \
  --agent rsl_rl_dagger_cfg_entry_point --checkpoint "$ALPHANIST_TEACHER" \
  --num_envs 16 --max_iterations 2 --visualizer none --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"

# Fresh privileged teacher in the same compact scene; no camera/DINO observations.
uv run --extra alphanist python -m isaaclab_tasks.contrib.nist.foveated.train \
  --task IsaacEye-AlphaNIST-StateTeacher-Franka \
  --num_envs 16 --max_iterations 2 --visualizer none --logger tensorboard
```

For visual-policy resume, supply its checkpoint with `--checkpoint` and the matching
agent recipe. `--max_iterations` specifies additional updates. Checkpoint observation
and action dimensions must remain compatible. Historical policies require further
training to learn the corrected grasp-recovery and symmetry-aware success behavior.

Select `--task IsaacEye-AlphaNIST-UniformScene-Franka` or
`--task IsaacEye-AlphaNIST-UniformWristScene-Franka` on the PPO command for matched
uniform camera comparisons. These baselines have motor actions only; BC is not registered.

For distributed training, replace the Python module invocation with:

```bash
uv run --extra alphanist python -m torch.distributed.run \
  --standalone --nproc_per_node=2 -m isaaclab_tasks.contrib.nist.foveated.train \
  --distributed --num_envs 16 --max_iterations 2 --visualizer none --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"
```

Environment counts are per GPU and divisible by four. Use a reset bank large enough
to cover every reset-label/assembly cell. Regenerate memory calibrations for this
simulator stack; old environment-count recommendations do not establish safe capacity.

Research setup, calibration, Osmo, camera tuning, browser replay and report tools
are integrated by the following research-tools PR in this stack.
