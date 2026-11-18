---
orphan: true
---

# Foveated AlphaNIST research

This repository is the primary AlphaNIST research workspace. IsaacEye's reusable sensors,
fixation helpers and DINO/fusion code remain in **fovi-dex**. AlphaNIST task
configs, policies and learning algorithms live in
`source/isaaclab_tasks/isaaclab_tasks/contrib/nist`. Newton and MuJoCo Warp remain
separate dependencies. The `alphanist` extra installs IsaacEye from that repository's
standalone `source/isaaceye` package, without installing the unrelated Dex task stack.

## Install

Authenticate Git for the private GitHub repositories and NVIDIA GitLab, then run:

```bash
uv sync --extra alphanist --extra wandb
```

To install the optional Isaac Sim runtime alongside perception, add `--extra isaacsim`
to the install command. This also works with `--extra alphanist-research`. The root
dependency overrides select a newer Click compatible with the Hugging Face stack;
Isaac Sim 6.2 headless PhysX stepping, RTX camera output, and DINO inference were
validated together with Click 8.5.1. This compatibility check does not establish
AlphaNIST training parity on Isaac Sim; the recipes below retain their native Warp
physics and renderer selections.

The source pins in `pyproject.toml` and `uv.lock` select the reviewed stack.
IsaacEye is pinned to the migration that removes its AlphaNIST package and task
entrypoint, plus the native SensorCamera ray-layout update (`41f6b160`). IsaacLab owns the existing `IsaacEye-AlphaNIST-*` task IDs; there is
one registration owner and no task-name migration is required. Other fovi-dex tasks
retain their implementations, shared dependencies and runtime setup. Advance the
IsaacEye pin to the accepted upstream revision after human merge.

The cameras use upstream Isaac Lab's standard Newton Warp renderer with SensorCamera
(from PR #9058). Shared sensors own their native ray layouts in IsaacEye; no
task-specific renderer or compatibility adapter is required. Recurrent PPO/DAgger
algorithms live with the task recipes. The validated AlphaNIST runtime is native Warp; historical AlphaNIST OVRTX preview/export adapters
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

The standard Isaac Lab CLI discovers all task IDs. The common camera task,
`IsaacContrib-Factory-Variant-Camera-Franka`, composes matching environment and PPO
recipes through `presets=foveated` (default), `presets=uniform_scene`, or
`presets=uniform_wrist_scene`. DAgger is available on the existing foveated task ID.

The camera-free compact scene/reset configuration lives in
`config/franka_factory_training_env_cfg.py`. Camera rigs and calibration live in
`config/camera_cfg.py`; `config/franka_factory_camera_env_cfg.py` composes each rig
and its observations onto that shared task. Recurrent models, storage, and PPO/DAgger
implementations live with their recipes in `config/agents/`. Task terms live in
`mdp/`, camera tools in `utils/camera.py`, and native rendering in
`isaaclab_newton.renderers.newton_warp_renderer`. The state teacher imports
no IsaacEye or Fovi code. Existing task IDs retain the same resolved recipes.

```bash
# PPO learns motor actions from rewards and gaze from oracle supervision.
uv run --extra alphanist isaaclab train \
  --task IsaacContrib-Factory-Variant-Camera-Franka --rl_library rsl_rl presets=foveated \
  --num_envs 16 --max_iterations 2 --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"

# BC/DAgger learns motor actions from a frozen privileged teacher.
uv run --extra alphanist isaaclab train \
  --task IsaacEye-AlphaNIST-Foveated-Franka --rl_library rsl_rl \
  --agent rsl_rl_dagger_cfg_entry_point --checkpoint "$ALPHANIST_TEACHER" \
  --num_envs 16 --max_iterations 2 --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"

# Fresh privileged teacher in the same compact scene; no camera/DINO observations.
uv run --extra alphanist isaaclab train --rl_library rsl_rl \
  --task IsaacEye-AlphaNIST-StateTeacher-Franka \
  --num_envs 16 --max_iterations 2 --logger tensorboard
```

For visual-policy resume, supply its checkpoint with `--checkpoint` and the matching
agent recipe. `--max_iterations` specifies additional updates. Checkpoint observation
and action dimensions must remain compatible. Historical policies require further
training to learn the corrected grasp-recovery and symmetry-aware success behavior.

Select `presets=uniform_scene` or `presets=uniform_wrist_scene` on the common camera
PPO command for matched uniform comparisons. The existing
`IsaacEye-AlphaNIST-UniformScene-Franka` and `IsaacEye-AlphaNIST-UniformWristScene-Franka`
IDs remain available. These baselines have motor actions only; BC is not registered.

For distributed PPO training, launch the same CLI under torchrun:

```bash
uv run --extra alphanist python -m torch.distributed.run \
  --standalone --nproc_per_node=2 -m isaaclab train \
  --task IsaacContrib-Factory-Variant-Camera-Franka --rl_library rsl_rl presets=foveated \
  --distributed --num_envs 16 --max_iterations 2 --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"
```

Environment counts are per GPU and divisible by four. Use a reset bank large enough
to cover every reset-label/assembly cell. Regenerate memory calibrations for this
simulator stack; old environment-count recommendations do not establish safe capacity.

## Optional gripper timing and joint diagnostics

The standard Factory tasks accept gripper commands every policy step. Select
`rate_limited_gripper` to keep the standard arm action and accept gripper commands
at 1 Hz instead:

```bash
uv run isaaclab train --task IsaacContrib-Factory-Variant-Franka --rl_library rsl_rl \
  presets=rate_limited_gripper
```

Change the rate with `env.actions.gripper_action.control_hz=2.0`. In Python, set
`control_hz=float("inf")` to accept every policy step, or omit the preset to retain
the original binary gripper action. Each environment accepts its first command
immediately after reset; intervening commands are ignored until its next decision
opportunity. Noninteger periods alternate between neighboring policy-step counts.
The action's `controller_state` returns the accepted open flag and normalized
cooldown as an `(N, 2)` tensor; zero cooldown means the next command can be accepted.
The flag describes accepted commands rather than measured finger positions. This
preset does not add policy observations or change the policy distribution/rewards;
policies intended for a slow gripper should account for its controller state.

Add `joint_diagnostics` to sample arm joint statistics once per simulated second:

```bash
uv run isaaclab train --task IsaacContrib-Factory-Variant-Franka --rl_library rsl_rl \
  presets=rate_limited_gripper,joint_diagnostics
```

Both presets also apply to the static `IsaacContrib-Factory-Franka` task. The
gripper preset applies where the task uses `RobotActionsCfg`; foveated recipes
with their own gaze-action configuration keep that configuration.

Diagnostics report `JointVel/rms_<joint>` [rad/s], normalized RMS utilization,
maximum utilization, and the fraction above each soft velocity limit. Torque
metrics report applied and computed RMS torque [N*m] and the fraction where they
differ by more than `1e-6`. With implicit actuators these are estimates, not
measured torques. Values summarize the environment population at the event time,
not every state between samples. They stay on the device until consumed by the
logger. Diagnostics add tensor reductions only when selected; no per-step host
synchronization is added by the diagnostic term.

To change the sampling interval, use, for example,
`env.events.joint_control_stats.interval_range_s=[0.2,0.2]`. The logger may aggregate
or repeat the most recent event sample at its own cadence. Higher sampling rates
increase reduction and logging costs. Existing reset, reward, success, and assembly
settings are unaffected by these options.

## Controller aware state PPO

`IsaacContrib-Factory-State-Heteroscedastic-Franka` trains a camera-free SimBa policy
with state-dependent Gaussian arm exploration and a 1 Hz gripper controller:

```bash
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Factory-State-Heteroscedastic-Franka \
  --num_envs 4096 --logger tensorboard

uv run isaaclab play --rl_library rsl_rl \
  --task IsaacContrib-Factory-State-Heteroscedastic-Franka \
  --checkpoint /path/to/model.pt --num_envs 16
```

The actor and critic consume 159 privileged state/history/controller values and
2,304 simulator-derived geometry values. No camera, DINO, or shared-decoder module
is used. The last two state features are the accepted gripper open flag and
normalized cooldown. The actor reads those raw features before normalization.
During cooldown it holds the accepted command and excludes the gripper from
likelihood, entropy, and KL calculations. PPO retains the rollout-time readiness
flag for its update. Arm standard deviations depend on state and are bounded to
`[0.05, 2.0]`; gripper standard deviation is a learned scalar.

Action means and Gaussian samples remain unbounded in policy units. The
`[0.05, 2.0]` bounds above apply to standard deviation, not action commands.
The task uses the standard managed environment, without an execution-clipping
subclass, and JIT/ONNX exports retain requested mean commands and gripper
cooldown holding. Command limits are a separate task-execution capability.
Action penalties apply to the arm, while accepted gripper switches have a
separate penalty. Each episode's first accepted command is free. The arm keeps
the vanilla relative target behavior.

This is an opt-in policy capability, not a reproduction of the November 1
reference experiment. The task retains the vanilla 20 assemblies, seven reset
phases, broad workspace, and success predicates. It does not load historical
reset banks, add endpoint/nut-face flips, or introduce a 20% uniform reset-cell
mixture. Start a fresh checkpoint; existing vanilla or visual checkpoints do not
establish compatibility with this observation/distribution contract. The recipe
defaults to seed 42, 50,000 updates, 32 rollout steps, four minibatches and five
learning epochs. Existing Factory and AlphaNIST tasks are unchanged.

## Optional face-independent nut seating

The state task keeps vanilla success criteria by default. Select bounded nut
seating explicitly with:

```bash
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Factory-State-Heteroscedastic-Franka \
  --num_envs 4096 --logger tensorboard presets=face_independent_nuts
```

This selects the existing `SymmetricVariantProgress` with its optional nut
seating check. For M4, M8, M12 and M16 nuts, it measures the lower face center in
bolt/assembly coordinates, accepting either face down and any axial yaw. Nut
success requires all three conditions:

- Face-center lateral distance at most 0.5 mm.
- Unsigned axis tilt at most 0.025 radians.
- Signed seating gap between -0.5 mm and `success_threshold` (1 mm by default).

The target plane is the assembled frame plus the nominal lower collision-face
height minus the legacy held-alignment height. It matches the reference
experiment's **legacy-depth** convention. It is not the bolt-head contact plane;
this geometric criterion does not establish thread engagement or detect mesh
intersection. The face heights are rounded collision-mesh measurements for the
bundled NIST assets. In particular, M16's legacy alignment point is below its
actual lower face, so simply reversing that point is insufficient.

Success reward, success termination, `extras["successes"]`, and progress metrics
all use the same updated flags. For nuts, `z_distance` becomes the signed face
seating gap, `xy_distance` the face-center lateral distance, and
`euler_xy_diff` the unsigned axis tilt. No dwell time or historical reset bank is
required. This option changes success semantics and should be held fixed when
comparing checkpoints or reset-sampling settings.

The preset also enables the existing equivalent-end handling for rods and pegs.
The new nut check leaves that implementation unchanged. An audit against the
personal reference implementation found these insertion differences:

| Behavior | Joint `SymmetricVariantProgress` | Personal reference |
| --- | --- | --- |
| Rod/peg symmetry center and opposite end | Center at local z = 25 mm; translate and rotate the endpoint together | Same center and endpoint geometry |
| Round-rod yaw | Any axial yaw | Any axial yaw |
| Rectangular-peg yaw | Any axial yaw | 4 mm peg: multiples of 90 degrees; other pegs: multiples of 180 degrees |
| Angular error | Absolute roll plus absolute pitch after selecting an end | Rod: axis tilt; peg: full rotation angle minimized over allowed symmetries |
| Lateral/depth criteria | Lateral < 2.5 mm, depth < `success_threshold`, with no lower depth bound | Same tolerances and one-sided depth criterion |

For example, a centered 8 mm peg rotated 90 degrees is accepted by the joint
criterion and rejected by the reference. A rod with roll = pitch = 0.015 radians
has joint angular error 0.030 but reference tilt approximately 0.0212 radians,
so only the reference accepts it. Matching those rod/peg criteria is separate
work; this preset does not establish full reference-task parity or training
performance. Reset flip augmentation is also separate.

## Research development and reproducible runtimes

Research code lives in `research/alpha_nist_tools` and its tests in
`research/tests`. Install the research extra for these
commands; it includes the `alphanist` extra and the preview/report dependencies:

```bash
uv sync --extra alphanist-research
uv run --no-sync python -m alpha_nist_tools.checkout --workspace ..
```

Keep this IsaacLab checkout in the new workspace next to the dependency checkouts.
`checkout` uses `alpha_nist_tools/revisions.json` and refuses to alter existing
checkouts at different revisions. The primary IsaacLab revision is the clean,
committed checkout used when building the bundle; it is recorded in the resulting
manifest. There is no separate research-tool checkout or runtime package.

The research launcher makes the softened SGS curriculum explicit: `kappa=0.25`,
`eps=0.25`. These defaults apply to research training, calibration and Osmo; override
both flags to run a different experiment. The resolved sampler settings are saved
in the native training configuration, and calibration records include them.

```bash
uv run --no-sync python -m alpha_nist_tools.train \
  --sgs-kappa 0.25 --sgs-eps 0.25 \
  --num_envs 16 --max_iterations 2 --visualizer none --logger tensorboard \
  env.observations.vision.tokens.params.reference="$ALPHANIST_DINO"
```

All task, teacher, DAgger, resume and distributed options from the preceding section
also work with `alpha_nist_tools.train`. Native task launchers retain their upstream
defaults; use the research launcher to select the softened curriculum.

Commit source changes before packaging. The builder verifies the asset bundle,
exports this checkout's locked Python requirements, and archives the current
IsaacLab and recorded external dependency sources. Bootstrap builds/installs
Newton, MuJoCo Warp, RSL-RL and IsaacEye from those source archives. Only assets,
weights, the bootstrap binary and the verified Fovi wheel are retained from the
historical bundle; historical simulator wheels and requirements are discarded.

```bash
uv run --no-sync python -m alpha_nist_tools.prepare \
  --runtime-bundle artifacts/legacy-runtime --output ../bundles/alphanist-team
# Add --checkpoint /absolute/path/model.pt to include resume.pt.
uv run --no-sync python -m alpha_nist_tools.bootstrap \
  --bundle ../bundles/alphanist-team --runtime ../runtimes/alphanist-team
```

Bootstrap verifies every input checksum and writes `runtime.json` with source
revisions, bundle identity and the merged asset root. Runtime directories must be
new. Run calibration with that runtime's Python and an allocated GPU UUID:

```bash
../runtimes/alphanist-team/.venv/bin/python -m alpha_nist_tools.calibrate \
  --bundle ../bundles/alphanist-team --recipe ppo --gpu-uuid "$GPU_UUID" \
  --output ../calibration/team-ppo
```

For BC, use `--recipe bc --checkpoint "$ALPHANIST_TEACHER"`. Calibrate each task,
recipe, initialization and curriculum independently. Selection requires a sustained
64-update run with normal episode lengths and distributed memory headroom. For a
bounded diagnostic, add `--counts 16 --probe-iterations 64`; this produces
measurements, not an approved environment-count selection. `--episode-steps` is a
reset-stress diagnostic only and cannot approve production counts.

Generate a reviewable Osmo spec using `selection.json` from this exact bundle:

```bash
uv run --no-sync python -m alpha_nist_tools.osmo \
  --bundle ../bundles/alphanist-team --recipe ppo --name alphanist-team-ppo \
  --storage-url "$BUNDLE_STORAGE_URL" --spec ../jobs/team-ppo.yaml \
  --calibration ../calibration/team-ppo/selection.json \
  --nodes 2 --gpus-per-node 4 --envs-per-gpu "$ENVS_PER_GPU"
```

The selected environment count, task, recipe, checkpoint and SGS settings must
match the calibration. Add `--submit` to upload and launch. Use `--nodes 8` and
`--gpus-per-node 4` for the current 32-GPU topology, after calibration on its GPUs.
Resume requires a bundle prepared with `--checkpoint` and launch `--resume`.

## Playback, camera tuning and browser reports

```bash
uv run --no-sync python -m alpha_nist_tools.play \
  --checkpoint "$POLICY_CHECKPOINT" --dino_checkpoint "$ALPHANIST_DINO" \
  --num_envs 4 --steps 100 --reset_every 25 --visualizer none \
  --output ../replays/team-smoke
uv run --no-sync python -m alpha_nist_tools.tune \
  --num_envs 4 --output ../camera-tuning/team
# Add --uniform for uniform cameras, or --smoke for bounded preview captures.
```

Playback restores saved model dimensions, resets recurrent state and saves retinal
snapshots. Uniform policies require the corresponding explicit `--task` selector.
The Viser tuner uses native Newton geometry and camera output, including the active
assembly variant; save its camera pose for subsequent captures.

`python -m alpha_nist_tools.report.record_ppo_snapshot --help` documents frozen
reset-bank recording, termination auditing and browser replay export. It accepts
`--checkpoint`, `--dino_checkpoint`, `--reset_bank`, `--run_id`, `--output`, and
`--task`. Browser assets and report templates ship with the `alpha-nist-research` package.
For browser UI checks, run `npm ci` in `research/`; its `build:replay`
script rebuilds the bundled viewer. The `scripts/check_*.cjs` utilities inspect a
generated capture with Playwright installed in the development environment. Run research unit checks with:

```bash
uv run --extra alphanist-research --extra test python -m pytest \
  research/tests -q
```
