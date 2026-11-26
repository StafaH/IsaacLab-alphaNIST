---
orphan: true
---

# AlphaNIST state-policy training

These recipes use the task IDs and presets on `main`. Run from the repository
root after installing the state/vision dependencies and W&B logger:

```bash
uv sync --locked --extra alphanist --extra wandb
```

Define this helper for single-GPU training with 4,096 environments. It selects
`octi-alpha-nist` explicitly; authenticate W&B before launching.

```bash
train_state() {
  uv run --no-sync isaaclab train --rl_library rsl_rl --num_envs 4096 \
    --logger wandb --log_project_name octi-alpha-nist "$@"
}
```

## StateTeacher versus Factory-Variant

`IsaacEye-AlphaNIST-StateTeacher-Franka` is a camera-free state/geometry teacher
recipe for visual-policy workflows, derived from `IsaacContrib-Factory-Variant-Franka`.
Both retain all 20 assemblies and seven reset phases, the variant policy
observations, standard actions and rewards, Newton/MuJoCo Warp physics, and
SimBa/Gaussian PPO. Both use the shared symmetry definitions for observations,
reset geometry, and success evaluation. StateTeacher differs in these ways:

- **Reset bank:** inherits the shared 8,192-state bank.
- **Layout and appearance:** centers the board at `(0.65, 0, NIST_BOARD_TOP_HEIGHT)`
  metres, where the current height is `0.0305`, removes fixed-asset x/y/yaw reset
  perturbations, and configures board/part materials with startup randomization.
- **Part starts and screening:** changes configured pick/random part-position
  ranges to x `[0.48, 0.8]`, y `[-0.15, 0.15]`, z `[0.035, 0.15]` metres,
  and tightens reset-bank workspace acceptance bounds.
- **Grasp tracking:** adds left/right fingertip contact sensors and grasp-fixation
  tracking for visual/gaze workflows. The tracking term does not end episodes.
- **Launch/logging defaults:** 64 environments instead of 4,096; W&B logging,
  experiment `nist_state_teacher_ppo`, and checkpoint interval 100 instead of
  64 updates. The helper above explicitly sets the environment count, logger,
  and W&B project.

The teacher recipe is declared in
[`franka_factory_camera_env_cfg.py`](../source/isaaclab_tasks/isaaclab_tasks/contrib/nist/config/franka_factory_camera_env_cfg.py),
including its camera-free scene. Its layout differs from the measured lab scene
used by the camera recipes; selecting StateTeacher does not enable a camera.

## 1. Factory-Variant baseline

```bash
train_state --task IsaacContrib-Factory-Variant-Franka
```

Uses 20 assemblies, seven reset phases, an 8,192-state bank, and Newton/MuJoCo
Warp. PPO defaults to 50,000 updates and checkpoints every 64 updates. Symmetry
is already enabled through the shared assembly declarations;
there is no separate success-term override to add.

## 2. Rate-limited gripper and arm clipping

```bash
train_state --task IsaacContrib-Factory-Variant-Franka \
  presets=rate_limited_gripper
```

The action preset accepts gripper changes at 1 Hz and clips processed arm
increments to the configured per-joint bounds. It retains the baseline
observations and rewards.

## 3. Controller-aware observations and rewards

```bash
train_state --task IsaacContrib-Factory-ControllerAware-Franka
```

Includes the actions from §2, normalized joint-velocity and gripper-controller
observations, clipped arm-command history, arm-only action costs, and an
accepted-gripper-switch penalty. Exploration uses the default bounded
state-dependent Gaussian policy.

## 4. State-dependent exploration

```bash
train_state --task IsaacContrib-Factory-Variant-Franka \
  presets=state_dependent_std
```

Explicitly selects the default native heteroscedastic Gaussian distribution
in the ordinary variant runner. It predicts bounded log standard deviations,
giving action standard deviations in `[0.05, 2.0]`, with initial noise of `1.0`.
It does not select controller-aware observations, rewards,
gripper decision masking, or arm clipping.

Use `presets=scalar_std` for the previous global-standard-deviation Gaussian.
State, recurrent vision, depth, and shared-decoder PPO tasks share these noise
defaults and presets, including the initial standard deviation of `1.0`.

## 5. Combine controller awareness and state-dependent exploration

```bash
train_state --task IsaacContrib-Factory-ControllerAware-Franka \
  presets=state_dependent_std --max_iterations 50000 --seed 42
```

Combines §3 with the native distribution from §4. It retains the reference PPO
settings of 32 rollout steps, four minibatches, and five learning epochs.
The run starts fresh unless resume options are explicitly supplied.

`IsaacContrib-Factory-State-Heteroscedastic-Franka` is a different, specialized
recipe: it uses `FactoryStateDecisionActor` and a decision-aware distribution.
Its arm noise is state-dependent; its gripper noise is global, and gripper
likelihood, entropy, and KL contributions are masked during controller cooldown.
Use that task only when this decision-aware policy behavior is intended. It is
not an alias for the generic exploration preset above.

## Sampling and reset defaults

Factory-Variant samples its reset bank using the configured beta success-guided
strategy (`target=0.66`, `kappa=1.0`) with `eps=1e-3` as a soft probability floor.
That floor is not a fixed 20% uniform mixture over populated assembly/phase cells.
The proposed `uniform_cell_mix` option is not on `main`.

Reset geometry uses the shared assembly profiles and symmetry definitions.
The former `augment_endpoints`, `augment_nut_faces`, `SymmetricVariantProgress`,
and `nut_seating` overrides are not current configuration options. Do not add
those overrides to these commands. Assembly-specific equivalences belong in the
shared symmetry declarations rather than a second success implementation.

## Multiple GPUs

For 16,384 total environments on four GPUs, launch the same task under torchrun
with 4,096 environments per process:

```bash
uv run --no-sync python -m torch.distributed.run \
  --standalone --nnodes 1 --nproc_per_node 4 --module isaaclab train \
  --distributed --task IsaacContrib-Factory-ControllerAware-Franka \
  --rl_library rsl_rl --num_envs 4096 --max_iterations 50000 --seed 42 \
  --logger wandb --log_project_name octi-alpha-nist \
  presets=state_dependent_std
```

For multiple nodes, use the same process count per node and supply the shared
rendezvous address and node rank. `--num_envs` is per process: four nodes with
four GPUs each need `--num_envs 1024` for 16,384 total environments.
