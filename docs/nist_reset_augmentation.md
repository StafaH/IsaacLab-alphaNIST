---
orphan: true
---

# NIST reset-bank symmetry augmentation

Factory variant tasks can augment a newly generated bank with opposite-end rod
and peg states. Set `env.events.reset_strategies.params.augment_endpoints=true`.
The default is false. Nut-face augmentation is independently selectable with
`env.events.reset_strategies.params.augment_nut_faces=true`, also false by default.
Historical bank files, manifests and loading infrastructure are not required.

For training in which either insertion end should succeed, also select the
existing equivalent-end success criterion:

```bash
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Factory-Variant-Franka --num_envs 4096 --logger tensorboard \
  env.events.reset_strategies.params.augment_endpoints=true \
  env.terminations.progress_context.func=isaaclab_tasks.contrib.nist.mdp.terminations:SymmetricVariantProgress
```

Tasks already using `SymmetricVariantProgress` need only the augmentation flag.
The state PPO task can use the same flag alongside its optional
`presets=face_independent_nuts` selection when that configuration is available.
Augmentation itself changes no success rules, observations, action distributions
or robot control. In particular, the existing progress criterion's treatment of
peg axial yaw remains unchanged.

During initial bank collection, each accepted source state is retained. For all
four round-rod and four rectangular-peg sizes, the collector proposes one copy
rotated 180 degrees about a transverse axis through the part's local center at
z = 25 mm. The authored endpoint moves with the rotation, preserving the center
of the nominal 50 mm part. Robot, fixed-asset and board states are retained;
each copy keeps its source assembly/reset-phase label.

The reset format stores root-link pose followed by world-frame center-of-mass
linear and angular velocity. Those velocity values stay unchanged when reversing
the authored endpoint. A root-point velocity shift would be inappropriate for
this format.

The collector temporarily installs the transformed pose, updates kinematics
without advancing physics, and applies the existing collision and bounds
acceptance checks. Only finite states passing those checks are appended. It
restores the source pose and COM velocity even if a check raises an exception.
Root-position bounds and sampled collision tests can reject a proposed copy;
successful source acceptance does not guarantee that its copy will be added.
This screening is not a guarantee of subsequent rollout stability or exact
mesh/dynamics symmetry.

`state_table_size` continues to specify the number of **source** states. The
final bank contains those states plus accepted copies, so it can grow to twice
that size if every source is eligible. Startup prints accepted/proposed copy
counts and final bank size. State storage and per-slot success-history memory
grow with that final size. Screening adds startup cost; training samples the
completed bank through its existing reset path.

Copies receive their own adaptive success histories. Sampling does not guarantee
a 50/50 endpoint split. A uniform assembly/phase-cell mixture, when enabled,
balances those cells rather than introducing a separate endpoint label. The
bank's existing probability and success heatmaps retain their assembly/phase
meaning.

This is state-distribution augmentation, distinct from recognizing equivalent
poses in the success definition or making policy observations symmetry invariant.
Compare augmentation on/off with identical success, control and sampling
settings, and evaluate each endpoint separately before claiming a training
benefit.

## Nut-face augmentation

Enable `env.events.reset_strategies.params.augment_nut_faces=true` to propose
one face-flipped copy of each accepted M4, M8, M12 and M16 nut source state.
It can be enabled alone or together with `augment_endpoints=true`; rods/pegs
and nuts are disjoint groups, so each eligible source gets at most one copy.

The per-size transforms match the reference experiment. Each rotates 180 degrees
about a transverse axis through the authored center, with the local phase
convention `Rz(phi) Rx(pi)`:

| Nut | Center z [mm] | Phase phi [degrees] |
| --- | --- | --- |
| M4 | 6.4135 | 120 |
| M8 | 12.590 | 300 |
| M12 | 17.9995 | 120 |
| M16 | 19.156 | 60 |

These are approximate symmetries of the threaded collision geometry. The common
screening path applies the existing collision/bounds checks to each live
candidate before appending it. It preserves the nominal center and stored world
COM velocity values, retains the source labels, and restores the live source
pose after screening. Nominal center preservation does not imply identical mesh,
COM position or inertia under a face flip.

This flag changes only the reset distribution. Use a compatible face-independent
nut-seating definition when either face should succeed. The state PPO task's
`presets=face_independent_nuts` option supplies the reference legacy-depth
criterion. For that task, combine the options as follows:

```bash
uv run isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Factory-State-Heteroscedastic-Franka \
  --num_envs 4096 --logger tensorboard presets=face_independent_nuts \
  env.events.reset_strategies.params.augment_nut_faces=true \
  env.events.reset_strategies.params.augment_endpoints=true
```

The same source-bank capacity, per-slot history and screening-cost rules apply
to both flags. Copies are generated and screened during initial bank collection,
then sampled at episode resets. There is no fresh flip applied at each policy
step, and no guaranteed 50/50 face split under adaptive sampling. Geometric
acceptance does not establish stable thread engagement or a training benefit.

## Endpoint selection during progress evaluation

Reset augmentation physically constructs additional starting states. The
opposite-end selection in `SymmetricVariantProgress` is a separate calculation
performed whenever the progress term is evaluated, normally once per policy
step after physics and before the success reward is computed.

The term expresses the part's local +z axis in the assembled target frame. If
its z component is negative, it evaluates the opposite endpoint and reverses
the alignment orientation for that comparison. It selects by axis direction,
not by choosing the tip nearest the hole. A subsequent evaluation can select
the other end as the part turns; no endpoint is permanently selected at reset.

For a 50 mm rod flipped upside down, its authored root can be 50 mm above the
target while the opposite end is at the insertion target. The progress term
measures from that opposite end so the authored root location does not prevent
success. It changes only the measurement frame and shared progress flags; it
does not rotate or teleport the rod, change policy observations, or command the
robot to insert a particular end.
