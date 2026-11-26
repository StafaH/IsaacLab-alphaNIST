---
orphan: true
---

# AlphaNIST state-policy training

The default `IsaacContrib-Factory-Variant-Franka` recipe uses the settings from
the [best state run](https://forge.coreweave.com/wandb/nvidia/octi-alpha-nist/runs/eps3-e670e2a70aa64fe4a41d1026)
where they still apply to the current task:

- The standard step gripper, unclipped arm actions, and success reward of 100 were
  already defaults.
- The reset bank holds 8,192 states. Its existing collector favors underfilled
  assembly/phase cells, and its beta sampler uses `eps=1e-3`.
- Reset screening uses 16,384 object points and 8,192 robot points. The full
  robot is checked against the board and fixed asset; the moving arm and hand
  are checked against the table. Both robot checks require 1 mm clearance.
- PPO uses bounded state-dependent Gaussian exploration (initial standard
  deviation 1.0), 50,000 updates, and a checkpoint every 64 updates.

The run's `dist2mm` setting was a 3D success override in an older progress
term. The current task uses variant-specific seating geometry (0.5 mm for
seated assemblies and 2.5 mm otherwise), so that override is not transferred.
This PR keeps the current shared success logic.

These are configuration defaults, not a claim that a new run has reproduced
the linked checkpoint's success rate. Environment count, logging destination,
and experiment name are launch choices. To use the run's 4,096 environments per
GPU and log to the same W&B project:

```bash
uv sync --locked --extra alphanist --extra wandb
uv run --no-sync isaaclab train --task IsaacContrib-Factory-Variant-Franka \
  --rl_library rsl_rl --num_envs 4096 --seed 42 \
  --logger wandb --log_project_name octi-alpha-nist
```

The state teacher and camera environments inherit the shared reset bank,
sampler, collision screening, rewards, and success geometry. Camera scenes
still shift the workspace and check their mount board. The recurrent visual
PPO actor uses the same bounded exploration with its own initial standard
deviation of 0.3. Two-wrist depth and shared-decoder actors keep their
architecture-specific Gaussian distributions.

Use `presets=scalar_std` to opt into the previous global-standard-deviation
Gaussian for the variant or recurrent visual PPO actor. The existing
`presets=state_dependent_std` selector remains valid and now selects the
default. Controller-aware actions and observations remain available with
`IsaacContrib-Factory-ControllerAware-Franka` or the
`presets=rate_limited_gripper` action preset.

For four GPUs with 4,096 environments per GPU:

```bash
uv run --no-sync python -m torch.distributed.run \
  --standalone --nnodes 1 --nproc_per_node 4 --module isaaclab train \
  --distributed --task IsaacContrib-Factory-Variant-Franka \
  --rl_library rsl_rl --num_envs 4096 --seed 42 \
  --logger wandb --log_project_name octi-alpha-nist
```
