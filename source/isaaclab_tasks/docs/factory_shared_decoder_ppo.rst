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
