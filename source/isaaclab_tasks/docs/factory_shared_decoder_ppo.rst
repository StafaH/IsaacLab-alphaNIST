Concurrent state and visual Factory PPO
======================================

``FactorySharedDecoderPPORunnerCfg`` trains two observation encoders and a shared
action decoder from scratch. Select it on the existing two-wrist depth task::

    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Factory-Variant-Depth-Franka \
        --agent rsl_rl_shared_decoder_cfg_entry_point --num_envs 16 \
        agent.algorithm.alignment_coef=0.1

Use ``agent.algorithm.alignment_coef=0.0`` for the matched sharing-only ablation.
Existing PPO and distillation entry points retain their original behavior.
This architecture requires a new checkpoint; existing teacher and visual PPO
checkpoints cannot be loaded directly into its different model structure.

To ablate decoder sharing while retaining the same latent alignment and rollout
training, set
``agent.actor.class_name=isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models:SeparateDecoderActor``.
This gives the state path its own decoder, initialized identically to the visual
decoder. The default Gaussian exploration scale remains shared. Visual-only
inference and export omit the state decoder.

Model and optimization contract
-------------------------------

The visual encoder receives ``proprio``, ``wrist_depth_1``, and ``wrist_depth_2``.
The state encoder receives the groups in ``state_actor`` (``policy`` and
``perception`` by default). Both produce 64-dimensional embeddings with a common,
non-affine LayerNorm. A single SimBa decoder consumes the selected embedding and
normalized proprioception, producing a shared Gaussian action distribution.
The privileged critic has a shared trunk and separate visual/state value outputs.
It also receives the deployment proprioception history. Recurrent policies are
unsupported; if extending to visual memory, its information must also be available
to the visual critic rather than assuming simulator state alone is sufficient.

Episodes select one controller until termination. The rollout buffer stores that
selection, the selected distribution's action likelihood, and a detached state
embedding computed with rollout-time parameters. Each PPO loss uses its generating
policy's trajectories and value head. Advantages are normalized independently per
path across learner ranks, and each path's loss is averaged independently of its
sample count. Shared parameters receive one optimizer update per minibatch.
Adaptive learning rates use the larger of the two path KL estimates.

Alignment minimizes mean squared error from the visual embedding to the stored
state embedding. It trains only the visual encoder and uses paired observations
from both controllers. State targets remain fixed across all optimization epochs
for a rollout. The state encoder and shared decoder receive PPO gradients.
Alignment alone cannot make information hidden from the cameras observable.

The initial state episode probability is 0.5. Between updates 5000 and 35000, a
cosine schedule reduces it to zero, along with the alignment coefficient and state
PPO weight. Ongoing episodes retain their controller until they end. Schedule
progress is saved and restored with checkpoints. Configure the bounds with
``schedule_start`` and ``schedule_end`` under ``agent.algorithm``. Setting initial
and final state probabilities equal keeps the rollout mixture constant, while
alignment still decays. A final state probability of zero is recommended for
evaluating a fully visual final training phase.

Set ``agent.algorithm.alignment_decay=false`` to keep the alignment coefficient
fixed throughout training while retaining the state rollout and PPO weight schedules.
For example, combine it with ``agent.algorithm.alignment_coef=0.1`` for a constant
0.1 alignment baseline. The default ``alignment_decay=true`` preserves cosine decay.

When ``env.compute_final_obs=true``, timeout bootstrap uses terminal observations
and the generating path's value head. Otherwise, the existing RSL-RL timeout
bootstrap convention is retained. RND, symmetry augmentation, and whole-model
``torch_compile_mode`` are unsupported by this initial implementation.

Inference and experiment comparison
-----------------------------------

The inference actor defaults to the visual path when the training-only route field
is absent. Its JIT and ONNX wrappers contain only the visual encoder, proprioception
normalizer, latent normalizer, and shared decoder. Privileged observations and the
state encoder are unnecessary at deployment. Two and three camera export are
supported by the existing image export wrappers.

Track ``visual_success_rate`` and ``state_success_rate`` separately alongside
``visual_kl``, ``state_kl``, ``latent_alignment``, ``state_rollout_fraction``, and
``alignment_weight`` in the learner loss metrics. Success rates are emitted only
when the corresponding controller completes episodes in that rollout. These are
training-distribution measurements; compare visual-only policies on a common held-out
reset distribution before drawing conclusions. Count both controllers' simulation
steps and compare wall-clock time as well as sample efficiency.

Run the focused contract tests with::

    uv run python -m pytest source/isaaclab_tasks/test/contrib/test_factory_variants.py -k shared_decoder

Before launching distributed experiments, verify single-GPU reset, stepping, and
PPO updates, followed by a short run at the intended learner world size.

Retaining state guidance
-------------------------

``agent.algorithm.state_rollout_prob_floor`` optionally clamps the scheduled
state-control probability. It defaults to ``None``. Set it
to 0.1, with initial probability 0.5 and final probability 0.0, to retain state
practice. For cosine weight
``w``, this yields ``p_state=max(0.1, 0.5*w)`` and the existing state PPO weighting
yields ``state_weight=max(0.2, w)``. The same setting can be used on the original
shared-decoder runner. It differs from setting ``state_rollout_prob_final=0.1``,
which changes the entire curve to ``0.1 + 0.4*w``.

Decision-aware control
-----------------------

``FactoryDecisionHeteroscedasticDistribution`` predicts seven arm means and
seven log standard deviations, with hard standard-deviation bounds [0.05, 2.0]
and initial standard deviation 1.0. The gripper has an observation-dependent mean
and one learned, observation-independent log standard deviation with the same bounds.
All initial action means are zero. This head has a different parameter layout
from RSL-RL's generic heteroscedastic head; checkpoints are not interchangeable.

The final two values in ``proprio`` are the accepted open-command flag and the
normalized remaining cooldown from
``RateLimitedBinaryJointPositionAction.controller_state``. They describe the
controller, not measured finger positions. Seven current arm velocities divided
by their soft velocity limits precede these values. The actor reads the raw
controller values before normalizing proprioception. During cooldown, it returns
the accepted signed gripper command and masks that dimension out of log probability,
entropy and KL. PPO minibatches obtain the same readiness from their stored observations.

The reusable ``factory_arm_action_l2`` and ``factory_arm_action_rate_l2`` terms
regularize only the seven arm commands, capping each squared-norm penalty at 5000.
``FactoryAcceptedGripperSwitch`` returns one when the accepted command changes
between open and closed. A weight of -0.0004 reproduces the experimental switch
cost. Ignored cooldown requests and the first command of an episode are free.
The reward manager scales reward weights by the control interval, as for other
reward terms.

Full-NIST experiment recipes
---------------------------

Two opt-in tasks put the reusable October and November experiment behavior in
tracked source. Both use the existing Newton MJWarp Factory physics configuration,
20 NIST assets, seven ordered reset categories, a 25 Hz policy, a 1 Hz gripper,
and two 128 x 128 wrist images with depth-validity channels and no image history.
They do not change the existing Factory tasks.

* ``IsaacContrib-Factory-Shared-Symmetry-Franka`` provides the October-style
  structured point-set/symmetry-pose state and critic encoders, 85-value visual
  proprioception, Gaussian exploration initialized at 0.3, and alignment/state
  guidance decaying from updates 5000 through 35000. Its held-object geometry
  budget is 1920 points, with eight axial samples, gear symmetries and explicit
  validity. The runner uses eager encoders, 16 minibatches, five PPO epochs,
  32-step rollouts, and a 50000-update budget.
* ``IsaacContrib-Factory-Shared-Decision-Franka`` provides the November-style
  flat geometry MLP state and critic encoders, 94-value visual proprioception,
  decision-aware exploration and constant 0.1 latent alignment. It retains
  state-controlled practice and state PPO weight after the original guidance
  decay. Its runner starts from scratch with a 100000-update budget; the historical
  checkpoint continuation, optimizer restore hooks and startup monkey patches
  are not included.

``FactorySharedEnv`` caps commands before the action manager stores them, so
observation histories and rewards see the executed commands. The original Gaussian
samples remain in PPO storage for likelihood calculations. Arm position-increment
caps are [0.14, 0.14, 0.13, 0.11, 0.21, 0.33, 0.63] rad, divided by the original
joint action scales to obtain policy-unit bounds; the gripper bound is 1.0.
These caps do not guarantee joint velocity-limit compliance. The two-camera JIT
and ONNX export wrappers use the same caps and gripper-holding rule. Deployments
must provide the two controller-state observations with the same meaning.

Reset banks and external artifacts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The decision recipe uses 80% adaptive sampling plus 20% uniform-cell sampling.
Its ``start_pick`` drop region spans x=[0, 0.5] m and y=[-0.5, 0.5] m and starts
with the grasp-width gripper initialization. The symmetry recipe retains the
small October pickup region and fully open initialization. Both retain the
legacy-depth nut success criterion. Endpoint/nut-face augmentation is represented
by the frozen bank data; fresh collection does not recreate that augmentation.

To use the historical distributions, supply their frozen banks separately:

.. code-block:: text

    /data/factory_banks/
        rank_00/
        ...
        rank_15/

Each directory contains ``train_bank.pt`` and ``bank_manifest.json`` for the
symmetry recipe, or ``flip_train_bank.pt`` and ``flip_manifest.json`` for the
decision recipe. ``env.reset_bank_root`` selects the root. By default, global
ranks 0--3 use ``rank_00``, ranks 4--7 use ``rank_01``, and so on. Configure this
mapping with ``env.reset_bank_ranks_per_file``. The loader reads each bank's count
and checks its SHA-256 before simulation; the reset accumulator also validates
embedded labels, asset/joint layout, state dimensions and finite values.

The November source banks were published as four W&B artifacts under
``nvr-srl/factory-state-control-analysis`` named
``fullnist-beta-rodpeg-nutfaces-20261101-d4adf0-node-00:v0`` through
``fullnist-beta-rodpeg-nutfaces-20261101-d4adf0-node-03:v0``. Preserve their
``rank_XX`` directories under a common root. The October banks require a copy of
the original sixteen-bank dataset; its manifests and hashes were recorded with
W&B run ``nvr-srl/factory-shared-decoder-ppo/b08252ed``. These datasets, the
MuJoCo-converted Franka USD and its referenced assets are external dependencies,
not files distributed by the task registration. Override
``env.scene.robot.spawn.usd_path`` when using the converted local asset.

For example, after supplying the matching banks and assets::

    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Factory-Shared-Decision-Franka --num_envs 1024 \
        renderer=newton_renderer env.reset_bank_root=/data/factory_banks

    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Factory-Shared-Symmetry-Franka --num_envs 1024 \
        renderer=newton_renderer env.reset_bank_root=/data/october_banks

The historical jobs used 64 GPUs, 1024 environments per GPU and seed 42. Use the
usual distributed launcher for that scale. The registered tasks preserve the
experimental behavior, not a bit-for-bit replay of archived runtime versions,
initialization hooks or simulator RNG streams. With no ``reset_bank_root``, the
existing accumulator generates new states; those are useful for smoke tests but
are not the historical reset datasets. Do not compare their training success
rates as if they sampled the same starts.

Four-asset Beta guidance presets
---------------------------------

``IsaacContrib-Factory-Shared-FourAsset-Beta-Franka`` assembles the four-asset
November 8 experiments on the same managed scene and decision-aware actor:

* ``presets=early_handoff`` corresponds to run ``26ab4e94`` (``r04_early_handoff``).
* ``presets=supervision_floor`` corresponds to run ``770825d9``
  (``r03_supervision_floor``) and is the default.

The assembly order is ``rod_insert_12mm``, ``rod_insert_16mm``,
``peg_insert_12mm``, ``peg_insert_16mm``. Both presets use the same seven reset
categories, 20% uniform-cell sampling, full pickup region, grasp-width gripper
initialization, command caps, arm-only penalties and accepted-switch reward as
the full-NIST decision recipe. The state and critic encoders are flat geometry
MLPs, and the actor receives two 128 x 128 depth-validity images and 94-value
proprioception. Both runners use seed 42, a 50000-update budget, 32-step rollouts,
16 minibatches and five PPO epochs. The historical runs used 16 GPUs with 1024
environments per GPU.

``FactoryDecisionBetaDistribution`` replaces the seven Gaussian arm actions with
Beta variables transformed into the calibrated policy-unit bounds. It retains
one Gaussian gripper mean and one learned, observation-independent gripper log
standard deviation, with the same cooldown holding and likelihood/entropy/KL
masking. Seven alpha and seven beta logits use ``softplus(logit) + 1``. Initial
symmetric concentrations are computed separately for each arm bound so every
initial raw-action standard deviation is 1.0 and every initial mean is zero.
The configured [0.05, 2.0] standard-deviation bounds apply to the Gaussian gripper;
the Beta arm variance is determined by its concentrations and action bounds.
Log probabilities and entropy include the action transformation's Jacobian.
The existing actor exports decode the Beta mean, apply the same caps, and hold
the accepted gripper command during cooldown.

These presets change only the guidance schedule. Alignment stays at 0.1. With
cosine weight ``w`` over the indicated interval:

.. list-table::
   :header-rows: 1

   * - Preset
     - Decay interval
     - State episode probability
     - State PPO weight
   * - ``early_handoff``
     - Updates 5000--15000
     - ``0.5*w``
     - ``w``
   * - ``supervision_floor``
     - Updates 5000--35000
     - ``0.1 + 0.4*w``
     - ``0.2 + 0.8*w``

Both explicitly disable ``state_rollout_prob_floor``. In particular, the
``supervision_floor`` experiment interpolates toward a nonzero final probability;
it does not clamp the original curve as the full-NIST November 13 recipe does.
No independent PPO-weight schedule is needed for these two experiments: the
existing ratio ``p_state / 0.5`` gives the archived supervision weights.

Supply the four-asset endpoint-paired bank artifact
``nvr-srl/factory-state-control-analysis/fourasset-beta-endpoint-flips-full-20261031:v0``
(digest ``f317eb6787bde32811f43ed99e2506aa``). Preserve its sixteen
``rank_00`` through ``rank_15`` directories. Each contains ``train_bank.pt`` and
``manifest.json``; the archived banks have 65520 training states per rank.
This task defaults to ``reset_bank_ranks_per_file=1``: global rank 7 reads
``rank_07``, rather than the full-NIST task's ``rank_01``. The bank filenames,
manifest name and rank mapping are task configuration fields; only the root
location must be supplied at launch. Bank hash, count and layout checks remain
enabled. Freshly collected banks do not recreate the historical endpoint copies.

For example, using the supplied artifacts and the required converted robot asset::

    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Factory-Shared-FourAsset-Beta-Franka --num_envs 1024 \
        presets=early_handoff renderer=newton_renderer \
        env.reset_bank_root=/data/fourasset_banks

    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Factory-Shared-FourAsset-Beta-Franka --num_envs 1024 \
        presets=supervision_floor renderer=newton_renderer \
        env.reset_bank_root=/data/fourasset_banks

Use the distributed launcher for the historical 16-GPU scale. These are
from-scratch recipes and do not introduce historical checkpoint-continuation
hooks or promise identical simulator RNG streams across runtime versions.

Full-NIST state-only distribution experiments
---------------------------------------------

These tasks use ordinary PPO with privileged state and geometry for both actor
and critic. They do not instantiate wrist cameras or train a visual student.
``FactoryStateDecisionActor`` extends SimBa and reads the last two raw ``policy``
features (accepted gripper command and remaining cooldown) before normalization.
It refreshes the gripper decision mask for each rollout and minibatch. Its
state/geometry exports apply the same command caps and hold the accepted gripper
command during cooldown.

The two registrations preserve these historical experiments:

* ``IsaacContrib-Factory-State-Beta-Franka`` corresponds to
  ``2026-11-01_07-36-03_allnist20_septfull_rankbanks163800_beta_16gpu4096_mb4_50k_s42_high04``
  (W&B run ``39919cb3``). It uses bounded Beta arm actions, original reset states,
  and the original nut success predicate (``nut_seating_target=None``).
* ``IsaacContrib-Factory-State-Heteroscedastic-Franka`` corresponds to
  ``2026-11-01_15-51-23_allnist20_septfull_floor20_heteroscedastic_endpoint_nutflips_16gpu4096_mb4_50k_s42_high05``
  (W&B run ``934dfb65``). It uses state-dependent Gaussian arm deviations,
  rod/peg endpoint and validated nut-face reset copies, and ``legacy_depth`` nut
  seating. This is not a distribution-only ablation of the first experiment.

Both use all 20 assets, seven reset phases, state shape ``[159]``, flat geometry
shape ``[2304]``, initial action standard deviation 1, calibrated arm command
caps, and the decision-aware 1 Hz Gaussian gripper. Both mix 20 percent uniform
asset/phase-cell sampling with adaptive sampling; ``floor20`` does not mean a
shared-decoder guidance floor here. PPO uses 32 steps, four minibatches, five
epochs, 50,000 updates and seed 42. The archived runs used 16 GPUs with 4096
environments per GPU. The remaining PPO settings inherit
``FactoryVariantPPORunnerCfg``.

The original nut rule checks authored alignment frames: lateral distance below
2.5 mm, signed height below 1 mm without a lower bound, and summed absolute
roll/pitch below 0.025 rad. ``legacy_depth`` keeps the authored assembly depth but
measures the appropriate nut face, accepts either face and ignores yaw. It
requires lateral face-center distance at most 0.5 mm, signed face gap between
-0.5 mm and 1 mm, and nut-axis tilt at most 0.025 rad. Neither condition verifies
thread engagement. Preserve the original predicate when reproducing the first
run; changing it to ``legacy_depth`` defines a different experiment.

External reset banks
^^^^^^^^^^^^^^^^^^^^

Download the following immutable ``v0`` artifacts from W&B project
``nvr-srl/factory-state-control-analysis``. Each prefix has four artifacts with
suffixes ``-node-00:v0`` through ``-node-03:v0``:

.. list-table:: State-only reset artifacts
   :header-rows: 1
   :widths: 15 55 30

   * - Recipe
     - Artifact prefix
     - Files in each rank directory
   * - Beta
     - ``fullnist-sept-state-banks-20261101-3f49c8``
     - ``train_bank.pt``, ``manifest.json``
   * - Heteroscedastic
     - ``fullnist-beta-rodpeg-nutfaces-20261101-d4adf0``
     - ``flip_train_bank.pt``, ``flip_manifest.json``

For example, the first Beta artifact is
``nvr-srl/factory-state-control-analysis/fullnist-sept-state-banks-20261101-3f49c8-node-00:v0``.
Download all four node artifacts into the same recipe-specific root, preserving
their ``rank_00`` through ``rank_15`` subdirectories. Node 0 contains ranks 0--3,
node 1 ranks 4--7, and so on. No artifact names are embedded in the environment
code, and training does not download artifacts automatically.

Both recipes default to ``env.reset_bank_ranks_per_file=1``: global rank 7 reads
``rank_07``. This selects a distinct reset pool for each GPU process; it does not
require different assets on different ranks. Beta banks contain 163800 training
states per rank (2620800 total); augmented banks contain 4205019 states in total,
with varying counts per rank. The loader reads each manifest's ``train.count``
and verifies the selected file against ``train.sha256``. Keep the manifest with
its bank. Do not substitute the four-asset banks or the October shared-decoder
banks.

After supplying banks and the converted Franka USD and referenced assets, a
single-GPU launch is::

    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Factory-State-Beta-Franka --num_envs 4096 \
        env.reset_bank_root=/data/fullnist_original_banks \
        env.scene.robot.spawn.usd_path=/data/franka/franka.usd

    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Factory-State-Heteroscedastic-Franka --num_envs 4096 \
        env.reset_bank_root=/data/fullnist_augmented_banks \
        env.scene.robot.spawn.usd_path=/data/franka/franka.usd

For the archived scale, use ``uv run isaaclab train_multigpu`` with the same
training arguments and torchrun settings for 16 total processes. For example,
on each of four four-GPU nodes, supply ``--num_gpus 4 --nnodes 4 --node_rank N
--master_addr HOST --master_port 29500``, replacing ``N`` with 0--3 and ``HOST``
with the reachable rank-zero host. Every process must see its rank's bank at the
configured root. Fewer GPUs or different bank mappings change reset exposure.

With no ``env.reset_bank_root``, the accumulator collects fresh states; these do
not reproduce the historical banks or their endpoint/nut-face augmentation.
The registrations reproduce the training setup with supplied external assets,
not exact checkpoint continuation, canonical parameter hashes, archived runtime
versions, or simulator RNG streams.
