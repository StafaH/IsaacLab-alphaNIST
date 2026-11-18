---
orphan: true
---

# NIST reset-bank endpoint augmentation

Factory variant tasks can augment a newly generated bank with opposite-end rod
and peg states. Set `env.events.reset_strategies.params.augment_endpoints=true`.
The default is false. Historical bank files, manifests and loading infrastructure
are not required.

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
benefit. Nut-face augmentation is not included.
