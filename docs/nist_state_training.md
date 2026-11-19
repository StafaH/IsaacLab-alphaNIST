---
orphan: true
---

# AlphaNIST state-policy training

Run from the repository root with the training environment installed. Examples
use one GPU and 4,096 environments; reduce that count for a smoke run.
For examples using them, integrate the features still in open MRs: sampling #7,
nut seating #8, endpoint/nut-face augmentation #9/#10, and command limits/history #11.

Define once in your shell:

```bash
train_state() {
  uv run --extra alphanist isaaclab train --rl_library rsl_rl --num_envs 4096 --logger tensorboard "$@"
}
```

## StateTeacher versus Factory-Variant

`IsaacEye-AlphaNIST-StateTeacher-Franka` is a camera-free state/geometry teacher
recipe for visual-policy workflows, derived from `IsaacContrib-Factory-Variant-Franka`.
It retains all 20 assemblies and seven reset phases, with the same observations,
actions, rewards, physics settings and SimBa/Gaussian policy. Its differences are:

- **Reset bank:** 2,000 stored states instead of 32,760.
- **Layout and appearance:** centers the board at `(0.65, 0, 0.0206)` metres,
  removes fixed-asset x/y/yaw reset perturbations, and sets display materials.
- **Part starts and screening:** changes configured pick/random part-position
  ranges to x `[0.48, 0.8]`, y `[-0.15, 0.15]`, z `[0.035, 0.15]` metres,
  and uses tighter reset-bank workspace acceptance bounds.
- **Success:** selects `SymmetricVariantProgress` instead of
  `variant_progress_context`, including equivalent rod/peg insertion ends and
  ignored axial yaw. Optional face-independent nut seating still requires #8.
- **Grasp tracking:** adds left/right fingertip contact sensors and grasp-fixation
  tracking for the visual/gaze workflows; that tracking term does not end episodes.
- **Launch/logging defaults:** 64 environments instead of 4,096; W&B project
  `fovi-alpha-nist` and experiment `nist_state_teacher_ppo`; checkpoint interval
  100 instead of 200 updates. The shell helper above overrides environment count
  and logger for every example.

## 1. Full AlphaNIST baseline

```bash
train_state --task IsaacContrib-Factory-Variant-Franka
```

Uses the full Factory-Variant scene/reset distribution: 20 assemblies, seven
reset phases and a 32,760-state bank. This is the base for the feature recipes below.
Following are independent feature selections; §7 combines them.

## 2. Symmetry-aware success

Add `SymmetricVariantProgress` to the full baseline:

```bash
train_state --task IsaacContrib-Factory-Variant-Franka \
  env.terminations.progress_context.func=isaaclab_tasks.contrib.nist.mdp.terminations:SymmetricVariantProgress
```

This evaluates equivalent rod/peg insertion ends and ignores their axial yaw.
Face-independent nut seating is an additional option from #8, enabled in §6/§7.

## 3. Rate-limited gripper + controller awareness

```bash
train_state --task IsaacContrib-Factory-ControllerAware-Franka
```

Uses a 1 Hz gripper, controller observations and arm/switch costs; #11 adds arm
command limits and capped arm-history observations. Exploration remains standard Gaussian.

## 4. State-dependent exploration

```bash
train_state --task IsaacContrib-Factory-State-Heteroscedastic-Franka
```

Adds state-dependent arm Gaussian standard deviations, bounded to [0.05, 2.0],
to the controller-aware environment in §3.

## 5. Add the sampling mixture

```bash
train_state --task IsaacContrib-Factory-ControllerAware-Franka \
  env.events.reset_strategies.params.uniform_cell_mix=0.2
```

Uses 80% adaptive sampling + 20% uniform coverage over populated assembly/phase cells.

## 6. Enable reset augmentation

```bash
train_state --task IsaacContrib-Factory-ControllerAware-Franka \
  env.events.reset_strategies.params.augment_endpoints=true \
  env.events.reset_strategies.params.augment_nut_faces=true \
  env.terminations.progress_context.func=isaaclab_tasks.contrib.nist.mdp.terminations:SymmetricVariantProgress \
  env.terminations.progress_context.params.nut_seating=true
```

Screens rod/peg endpoint and nut-face copies during initial bank collection, then
samples them at resets. The last two overrides select compatible face-independent
nut success from #8 (default lateral/penetration tolerances: 0.5 mm).

## 7. All features (November-like)

```bash
train_state --task IsaacContrib-Factory-State-Heteroscedastic-Franka \
  --max_iterations 50000 \
  agent.seed=42 env.seed=42 agent.save_interval=500 agent.resume=false \
  env.events.reset_strategies.params.uniform_cell_mix=0.2 \
  env.events.reset_strategies.params.augment_endpoints=true \
  env.events.reset_strategies.params.augment_nut_faces=true \
  env.terminations.progress_context.func=isaaclab_tasks.contrib.nist.mdp.terminations:SymmetricVariantProgress \
  env.terminations.progress_context.params.nut_seating=true
```

The state recipe supplies 32 rollout steps, four minibatches, five learning epochs
and arm standard deviations bounded to [0.05, 2.0].

For multiple GPUs, change `isaaclab train` in the helper to
`isaaclab train_multigpu --num_gpus N`; environment counts are per GPU. The reference
used four nodes × four GPUs. These commands retain the default PhysX backend;
append `presets=newton_mjwarp` to select kitless Newton instead.
