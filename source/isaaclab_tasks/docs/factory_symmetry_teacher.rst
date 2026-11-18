Experimental symmetry-aware Factory teacher inputs
==================================================

This opt-in teacher experiment uses ``FactorySymmetryEnvCfg`` and
``FactorySymmetryPPORunnerCfg``. It requires a new teacher checkpoint. Existing
Factory tasks and checkpoint observation contracts are unchanged. These classes
are registered as ``IsaacContrib-Factory-Variant-Symmetry-Franka``. The matched
``IsaacContrib-Factory-Variant-Symmetry-Baseline-Franka`` task retains the original
teacher inputs and runner with the same success conditions. Reset semantics
remain those of ``FactoryVariantEnvCfg``; NIST rod/peg success uses the equivalent
insertion conditions below. Validate physical asset symmetry before a training
campaign. Select the rod sampling order with ``env.rod_axial_samples=8`` or ``16``
on the symmetry task. The baseline does not use this setting.

Inputs and encoders
-------------------

* ``policy`` retains five observations of joint positions, previous actions, and
  end-effector linear/angular velocity. It removes the quaternion pose term.
* ``perception`` contains fixed, held, and robot points in that order, shaped
  ``(768, 3)``. Coordinates remain in the robot-base frame, in meters. A shared
  pointwise ``3 -> 32 -> 64`` MLP and separate max pooling for the three object
  roles produce features projected to 128 values. There are no point IDs,
  per-slot normalizers, independent object scaling, or learned frame alignment.
* ``alignment`` contains five observations of unordered pose candidates. Each
  candidate has held-center displacement relative to the fixed target tip [m],
  two columns of the relative rotation matrix (six values), and a validity mask.
  The displacement is expressed in the target frame. A shared ``9 -> 64 -> 64``
  MLP is mean-pooled over valid candidates independently at each history step;
  the five pooled features are concatenated and projected to 128 values. Raw
  rotation matrices are never averaged. Zero-mask padding cannot affect pooling.

For the current Franka, default shapes including batch size N are ``(N, 115)``,
``(N, 768, 3)``, and ``(N, 5, 16, 10)`` respectively. The actor and critic each
have their own encoders. Encoder-input normalization must remain disabled;
normalization of the passthrough robot-state group remains enabled.

Compiled encoder training
-------------------------

``FactorySymmetryPPORunnerCfg`` enables ``torch.compile`` for CUDA training of
both actor and critic encoders. The saved encoder configuration records
``compile_training=True`` and ``training_chunk_size=512`` for ``perception`` or
``2048`` for ``alignment``. A chunk is a slice of the PPO minibatch along its
observation dimension; it retains every point, pose candidate, and history step
within each observation. Activation checkpointing recomputes each chunk during
backpropagation to limit activation memory. Compilation does not introduce
mixed precision; the standard teacher continues to train in FP32.

Compilation is lazy: the first gradient-enabled CUDA forward compiles the chunk
function. Allow for startup time and provide the C/C++ compiler required by
PyTorch's Inductor backend on each training host. New minibatch shapes can
trigger further compilation. For distributed launches, prepare the runtime and
warm the compiler cache before measuring steady-state throughput. See the
`PyTorch compiler caching guidance
<https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html>`_.

Rollout collection under ``torch.no_grad()``, evaluation, and exported inference
use the eager encoder path. CPU training uses eager checkpointed chunks without
invoking the compiler. Parameter names, optimizer parameters, and checkpoint
weight keys are unchanged, so existing symmetry-teacher checkpoints can be loaded.
These settings do not change the observation or action contract.

To compare eager and compiled training with identical chunk sizes, disable the
four compile flags in the training CLI overrides::

    agent.actor.encoder_cfg.perception.compile_training=False
    agent.actor.encoder_cfg.alignment.compile_training=False
    agent.critic.encoder_cfg.perception.compile_training=False
    agent.critic.encoder_cfg.alignment.compile_training=False

Set ``training_chunk_size=null`` as well to restore the original unchunked
execution. Generic ``PointSetEncoderCfg`` and ``SymmetryPoseEncoderCfg`` retain
``compile_training=False`` and ``training_chunk_size=None`` defaults; other
Factory runners keep their existing execution settings. BF16 remains outside
this configuration.

One symmetry definition for both branches
-----------------------------------------

``factory_symmetry`` supplies the held-object center and local finite rotation
set. Rotations act about that center, not the authored root at an endpoint.
The point sampler uses complete orbits of seed points, while the pose observation
right-multiplies relative rotations by precisely the same group.

* NIST rods: K axial rotations and their end-for-end counterparts, 2K candidates.
* NIST peg 4: four axial orientations with end reversal, eight candidates.
* NIST pegs 8/12/16: two axial orientations with end reversal, four candidates.
* With gear symmetry disabled, other assets (including IndustReal variants) use
  identity only. Their authored
  origin is retained until centered geometry and symmetries are explicitly
  validated. No symmetry is inferred from an asset's name or silhouette.

Set ``FactorySymmetryEnvCfg(rod_axial_samples=16)`` to configure both observation
branches together. The default is K=8. Each held cloud retains 256 points:
16 seeds times 16 group elements at K=8, or eight seeds times 32 elements at K=16.
Without validity masks, the point budget must be divisible by every active group
order. Never truncate
or individually subsample completed orbits. Fixed and robot clouds are unchanged.
The preparation happens once, before rollout; subsequent steps only transform
points as in the original scene-cloud implementation.

This provides finite-group invariance up to floating-point error, including
end reversal. Arbitrary rod axial rotations remain an approximation. There is
no angle quantization or dynamically selected endpoint. The target socket frame
is retained; this experiment does not quotient socket-frame symmetries.

Nominal cylinder/prism symmetry is not proof of exact collision or dynamical
symmetry. Measured mesh imperfections, mass distribution, socket clearance,
threading, keys, and asymmetric ends require physical validation. These features
do not alter or repair asset geometry.

Validation
----------

Run the narrow unit and integration-contract tests with::

    uv run python -m pytest source/isaaclab_tasks/test/contrib/test_factory_variants.py -k factory_symmetry

Tests cover finite-group point/pose/action invariance, five-step history,
point permutation, masked padding, preservation of non-square peg quarter-turn
information, unknown-asset identity behavior, and invalid point budgets. The
old permanently sampled cloud is included as a negative control.

Before training, also run a simulator reset/step and short PPO update check,
measure arbitrary-angle feature drift for K=8 and K=16, and benchmark forward,
backward, and activation memory at the intended minibatch size. Repeat the angle
sweep on trained actions and values: small untrained feature drift does not
establish learned-policy robustness. Point-set encoders have fewer parameters
but can have substantially larger activation memory than the flattened MLP.

Equivalent insertion conditions
-------------------------------

``symmetry_progress_context`` supplies both the existing success reward and
success termination. For NIST rods it accepts either end and any axial rotation;
for NIST pegs it accepts either end and the finite rotations listed above. The
assembled socket frame remains fixed. Other assets retain their original success
conditions. Existing Factory configurations are unchanged.

All checks must hold for the same equivalent pose: lateral distance below
2.5 mm, angular error below 0.025 rad, and axial displacement below +1 mm relative
to the assembled pose. The legacy depth criterion is retained, with no lower
bound. Signed ``z_distance`` remains available to diagnose excessive depth.
Rod angular error is axis tilt; peg angular error is the full rotation angle
modulo its symmetry group, including yaw unlike the legacy orientation check.
The tolerances are explicit ``progress_context.params`` settings.

Diagnostics retain ``xy_distance``, ``z_distance``, and ``euler_xy_diff`` for
compatibility; the last now reports the symmetry-aware angle for supported
assets. All three describe one candidate, selected by the minimum maximum
normalized error. Thus a successful candidate always wins, without mixing an
endpoint's depth with the opposite endpoint's orientation. Candidate selection
only affects task metrics, never the observation history or object frame.

Experimental gear observations and masked point sets
----------------------------------------------------

``env.gear_symmetry=True`` opts into NIST gear observation symmetry: 20, 40,
and 60 axial rotations for small, medium, and large gears respectively. Their
authored shaft centers are used; top/bottom flips are not included. Both the
point-cloud and relative-pose branches use the same group. This changes the
observation shapes and requires a new checkpoint. The default remains disabled.

The current variant scene contains the held gear and the gear base, without
neighboring gears. Physical probes found that half-tooth rotations also seat
on the shaft. Consequently, gear success retains the existing shaft-seating
test; this option does not introduce a tooth-phase alignment requirement.
``FactorySymmetry.insertion_success`` separately identifies assets validated
for the rod/peg insertion-error contract, independently of ``reversible``.

With gears enabled, the cloud adds a fourth validity channel. The point encoder
ignores invalid points before its shared MLP and max pooling; empty groups pool
to zero. Validity is updated from the selected held variant each observation.
The original three-coordinate interface and encoder weights remain supported.
``symmetry_complete_points_masked`` retains complete orbits, pads the unused
budget, and returns a boolean mask. The strict ``symmetry_complete_points``
API still rejects non-divisible budgets.

At 256 held points, each gear has 240 valid points: 12, 6, or 4 independent seeds.
A surface-coverage screening over 30 sampling seeds found this insufficient for
the medium/large gears. For a gear experiment, use 1,920 held points with matching
actor and critic encoder counts::

    env.gear_symmetry=True
    env.observations.perception.scene_point_cloud.params.held_num_points=1920
    agent.actor.encoder_cfg.perception.point_counts=[256,1920,256]
    agent.critic.encoder_cfg.perception.point_counts=[256,1920,256]

This gives 96/48/32 gear seeds and 2,432 total points per observation. Relative to
the default 768 XYZ points, pointwise encoder work scales with approximately
3.17 times as many points, and XYZ-plus-mask observation storage is 4.22 times
larger. These ratios exclude the other policy inputs and network layers. Check
memory at the intended PPO minibatch size before scaling training. Improved
surface coverage is not evidence of improved policy learning.

Nuts and other asset families
-----------------------------

Nuts remain identity-only. Passive and controlled-rotation probes of the four
NIST nut sizes supported thread contact with either face downward, but showed
yaw-dependent and face-dependent engagement heights. Short driven motions
followed the configured pitch in both orientations. A longer controlled probe
from engaged starts brought M8/M12/M16 within 0.5 mm of the reference seating
height with either face downward; M4 retained approximately 3--4 mm after 30 s.
These checks did not establish full insertion from above, exact flip symmetry, or interchangeability
at fixed thread phase. Do not discard thread phase based on the exterior hexagon.

A subsequent flip audit evaluated visual and collision meshes separately,
searched the six exterior-compatible flip axes, and refined the best angle and
center against surface distance. Held-out collision-surface samples retained
95th-percentile thread-region errors of approximately 0.20/0.10/0.10/0.13 mm
for M4/M8/M12/M16. These are approximate candidate flips, not established exact
symmetries of the authored assets. Combining visual and collision surfaces in
one distance query can underestimate this mismatch.

Paired contact probes compared unchanged, duplicate, and candidate-flipped
states over six yaw phases per nut. Both faces advanced under the same world
wrench controller. M16 retained a median 0.224 mm final-height difference after
10 s, compared with 0.046 mm between unchanged duplicates. M4 and M12 also
showed appreciable duplicate-run variability, so their driven results do not
isolate flip effects. Approximate flip invariance remains a learning ablation,
not a validated default. No explicit thread-phase feature is required merely to
retain information: the existing identity-only relative rotation and collision
cloud preserve it. A future flip-aware task must also update the authored
bottom-face alignment and upright-orientation success checks; changing observations
alone would leave conflicting task semantics.

The IndustReal geometry screening independently found candidate rod/peg
symmetries, but their centers and insertion offsets differ from NIST assets.
Their metadata and success behavior remain unchanged pending physical checks.

Experimental face-independent nut success
-----------------------------------------

The symmetry teacher and its matched baseline expose an optional nut seating
detector through ``env.terminations.progress_context.params``:

* ``nut_seating_target=None`` preserves existing nut success behavior (default).
* ``nut_seating_target=bolt_head`` measures the face toward the bolt head against
  the physical head plane, at 4/8/12/10 mm in the M4/M8/M12/M16 bolt frames.
* ``nut_seating_target=legacy_depth`` preserves the upright physical placement
  implied by the old assembled offsets, while accepting either face. These
  offsets describe partial threading, not contact with the bolt head.

Both enabled modes ignore yaw, use the absolute dot product of the nut and bolt
axes for tilt, and measure lateral distance at the selected face center. Default
tolerances are 0.5 mm laterally, 0.025 rad in tilt, and an axial interval from
-0.5 mm to the existing ``success_threshold`` (+1 mm by default). Success is
immediate when all conditions hold for one control step, matching the existing
tasks. Success reward and termination use the same geometric conditions. Other asset success behavior is
unchanged. Observation symmetry, reset sampling, and dense path rewards are not
modified by this detector.

Nut face heights were measured from the collision meshes. In particular, the
M16 collision bottom is at 12.656 mm, while its old authored bottom keypoint is
at 10 mm. The legacy-depth mode compensates for this discrepancy rather than
silently changing the upright target. Face-center checks do not establish that
internal threads are collision-free; the detector rejects axial overtravel but
is not a mesh-intersection test.

Physical bolt-head seating remains experimental. Scripted trials from above
the bolt reached stable submillimeter gaps for several M8/M12 starts. After
270 simulated seconds, all six tested M4 face/yaw combinations reached stable
0.47--0.49 mm gaps. Engaged M16 trials stopped at approximately 1.34--1.42 mm;
the detector correctly rejected these under the 1 mm threshold. Some starts
lost engagement and fell away. Do not interpret passing analytic pose tests as
validation of all physical starts.

Nut observation ablation
------------------------

``env.nut_symmetry=identity`` uses a centered, face-sensitive nut pose and the
ordinary sampled collision cloud. ``env.nut_symmetry=flip`` uses the same center
and encoders, with two pose candidates and complete two-point orbits. Both modes
retain axial thread phase: no sixfold yaw pooling is applied. None (the default)
preserves the previous nut observation origin and sampling. The optional flip is
an approximation of the authored geometry and requires a new checkpoint.

The candidate transform is a transverse half-turn followed by an axial rotation
of 120/300/120/60 degrees for M4/M8/M12/M16, about each collision midplane.
These angles are the rounded exterior-compatible candidates from the mesh audit,
not additional equivalent yaw angles. ``FactorySymmetry.flip_yaw`` stores this
axial component in radians; its default of zero preserves rod/peg behavior.

``reset_variant_held_asset_on_fixed_asset(nut_face_flip=True)`` applies the same
candidate transform after sampling the nut's assembly pose. Other assets and the
default reset path are unchanged. Flipping a pose does not guarantee contact
validity: reset-bank generation must still apply collision and IK acceptance.
For balanced experiments, use separate reset labels for the two faces and
uniform joint-cell sampling across face and nut size, sharing one bank between
the observation variants. Use an upright gripper solve when grasping flipped
nuts so the arm is not asked to approach from below the workspace.

The existing Factory reward contains terminal success and action/torque/failure
penalties, with no dense insertion-path reward. A matched observation comparison
can retain these rewards and use ``nut_seating_target=legacy_depth`` in both arms
of the experiment; adding dense shaping would be a separate change.

State-dependent exploration
---------------------------

The Factory ``SimBaModel`` supports RSL-RL's
``HeteroscedasticGaussianDistribution`` through the actor's ``distribution_cfg``.
It predicts a mean and standard deviation for each action from the current
observations. With ``std_type="log"``, the second output predicts log standard
deviation; the distribution's ``std_range`` still uses standard-deviation units.
This differs from ``GaussianDistribution``, which learns one state-independent
standard deviation per action. The default distribution is unchanged.

Changing the distribution requires a new actor checkpoint because the output
head has a different shape. Deterministic export retains only the mean actions.
Neither distribution bounds sampled actions; execution clipping remains a
separate ``clip_actions`` runner setting.

Short visual history
--------------------

``SimBaModelCfg.DepthHistoryEncoderCfg`` optionally encodes a camera group with
shape ``(T, H, W, 2)``. Set that group's image observation term's
``history_length=3`` and ``flatten_history_dim=False``, then select this encoder
for the matching actor group. Repeat for each camera used by the actor.
The observation manager supplies oldest-to-newest frames and fills history with
the first new observation after an episode reset. Three consecutive frames span
0.08 seconds at a 0.04-second control period.

Each camera shares its frame encoder across time. Ordered frame features are
concatenated and projected back to ``output_dim``; both average pooling and
spatial softmax are supported. Gradients flow through every frame during PPO
updates, without caching stale features. Cameras retain separate encoder weights.
The single-frame encoder and existing task defaults are unchanged. History models
require new checkpoints and history observations during playback and deployment.

Raw image rollout storage scales linearly with history length; convolution work
also increases. Validate GPU memory and throughput before scaling environment
counts. At 512 environments, 32 rollout steps, three 128-by-128 cameras, two
float32 channels and three frames, raw depth rollout tensors alone use 18 GiB.

Set ``checkpoint_frames=True`` on the history encoder to recompute frame
activations during backpropagation instead of retaining them. This reduces
training memory at the cost of extra CNN computation, without changing the
model's outputs or gradients. Rollout inference and exported inference do not
use activation checkpointing.
