Factory depth continuation experiments
=====================================

The existing three-camera reach task remains the continuation baseline. Five
additional tasks were added for controlled comparisons:

* ``IsaacContrib-Factory-Variant-Depth-ThirdPerson-Reach-Insertion-Mixture-Franka``:
  30% ``start_pick``, 30% ``start_random``, and 40% ``grasped_near_goal``;
  a requested 6,144-state bank with balanced assets within each phase.
* ``IsaacContrib-Factory-Variant-Depth-ThirdPerson-Reach-Grasp-Insertion-Mixture-Franka``:
  30% ``start_pick``, 30% ``start_random``, 20% ``grasped_near_goal``, and
  20% ``start_near_grasped``; a requested 8,192-state bank.
* ``IsaacContrib-Factory-Variant-Depth-FourCamera-Reach-Franka``:
  the original reach resets and both wrist views, plus the baseline external
  view and a second external depth camera at (0.721579, -0.500959, 0.372056) m.
  It looks at the baseline optical-axis intersection with Z=0,
  (0.519385, 0.139319, 0) m, using world +Z as the up reference.

* ``IsaacContrib-Factory-Variant-Depth-FourCamera-Reach-Insertion-Mixture-Franka``:
  the four-camera setup with the 30%/30%/40% reach and insertion mixture.

* ``IsaacContrib-Factory-Variant-Depth-Wrist-Reach-Insertion-Mixture-Franka``:
  the same 30%/30%/40% mixture using only the two wrist views. Its default
  distillation entry point uses the mixed rollout algorithm.

Reset weights describe episode starts, not fractions of training transitions.
Shorter episodes contribute fewer transitions. Native camera resolutions and
intrinsics match the three-camera baseline; student depth is resized to 128 by
128. The fourth view has an independent encoder and requires a four-camera
student checkpoint or scratch training. The privileged teacher is unchanged.

Use ``rsl_rl_distillation_cfg_entry_point`` with these tasks. Existing task
registrations and their default reset distributions were preserved.

The three-camera reach, three- and four-phase mixtures, and four-camera
three-phase mixture also expose ``rsl_rl_mixed_distillation_cfg_entry_point``
for experimental teacher/student episode collection (25% teacher by default).
Evaluate student-only success separately from its mixed rollout metrics.

Teacher episode curriculum
--------------------------

Mixed distillation optionally accepts ``agent.algorithm.teacher_rollout_prob_final``.
The default ``None`` preserves a constant mixture. When set, the probability
decays with a cosine from ``teacher_rollout_prob`` to the final value between
``teacher_rollout_decay_start`` and ``teacher_rollout_decay_end`` completed
learning updates (defaults 5,000 and 35,000). Controller choices for ongoing
episodes are retained; only new episodes use the updated probability.

The checkpoint stores the schedule's update count and pause flag under
``teacher_rollout_schedule``. An evaluation coordinator can set
``teacher_rollout_schedule_paused`` on the algorithm, or ``paused`` in that
checkpoint entry, to hold the probability while training continues. The
algorithm itself does not run evaluations or detect regressions. Resuming a
legacy checkpoint initializes schedule progress from its completed iteration;
loading weights without iteration state does not restore the schedule.
``Loss/teacher_episode_probability`` logs the requested episode fraction and
``Loss/teacher_schedule_paused`` records whether decay is paused. Continue to
use ``Mix/teacher_rollout_fraction`` for the realized transition fraction.

Mixed rollout metrics
---------------------

``agent.algorithm.teacher_rollout_prob`` chooses a controller at each episode
start and keeps that controller until termination. It is not a per-step mixture.
``Mix/teacher_rollout_fraction`` reports the fraction of active environments
controlled by the teacher, which can differ from the requested episode fraction.

For Factory environments, ``Mix/{teacher,student}_{rollout,cumulative}_`` metrics
report completed episodes, successes, timeouts, and success rates separately.
Rollout counts cover the most recent collection window; cumulative counts cover
the current process lifetime and restart when training resumes. Rates are omitted
when no episode completed. Outcomes are attributed before controller resampling.
A timeout and success may coincide and are counted independently. These counters
are per process; combined environment success metrics still mix both controllers.
Use student-only evaluation on held-out starts to compare policy performance.

Recovery and balanced replay (experimental)
-------------------------------------------

Override ``agent.algorithm.class_name`` with
``isaaclab_tasks.contrib.nist.config.agents.recovery_distillation:RecoveryDistillation``
using the mixed-distillation entry point. Defaults preserve whole-episode
collection and disable replay. This algorithm supports feedforward students only.

* ``recovery_teacher_steps=64`` alternates 8 student-controlled steps (configured
  by ``recovery_student_steps``) with 64 deterministic teacher recovery steps.
  Each reset starts a student segment. This replaces episode-level controller
  selection. ``Mix/assisted_*`` outcomes must not be interpreted as student-only
  success; use independent deterministic evaluation. The nominal teacher fraction
  is 64/72, but episode termination changes the realized fraction.
* ``replay_fraction=0.5`` replaces half of each existing minibatch with replay,
  without adding optimizer updates. Replay sampling chooses controller, reset cell
  (phase and asset), and stage uniformly among available groups at each level.
  Stages are the first 16 steps, near assembly (XY < 0.03 m, |Z| < 0.06 m,
  tilt < 15 degrees), and other motion. These are sampling proxies, not success
  definitions. Privileged geometry never enters student observations.
* Replay stores up to ``replay_capacity_per_stratum=128`` recent observations per
  group on CPU, inserting approximately ``replay_insert_per_rollout=256`` samples
  per rollout. Depth/validity images are stored in float16; proprioception and
  teacher labels retain their original precision. Four 128-square, two-channel
  images across 72 full strata occupy approximately 2.4 GB, plus other fields.
* ``save_replay(path)`` and ``load_replay(path)`` persist replay separately at
  training-block boundaries. Model checkpoints alone do not contain replay;
  resuming them without that sidecar starts an empty buffer. A sidecar must come
  from the same experiment, observation schema, and teacher.

``Loss/pre_update_mse`` and its ``early``, ``later``, ``teacher``, and ``student``
variants measure action error during collection, before fitting that rollout.
``Loss/replay_samples`` and ``Loss/replay_strata`` expose buffer occupancy.
Report fixed held-out teacher-observation error and deterministic closed-loop
success by reset phase and asset alongside these training metrics. Epoch count
and training loss alone do not measure recovery competence.

Joint-action mixture distillation (experimental)
------------------------------------------------

The opt-in ``MixtureSimBaModel`` and ``MixtureDistillation`` classes in
``config.agents.mixture_distillation`` support a ``JointGaussianMixture`` output
head. Configure these three classes together in a distillation runner; existing
runners retain their Gaussian head and MSE objective. The student emits one
weight and a whole action vector per component (three components by default).
The likelihood standard deviation is fixed at 1.0 in normalized action units.
Training minimizes twice the joint negative log likelihood per action dimension;
a one-component unit-variance head therefore has the same gradient as MSE.

Rollouts select the highest-weight component, retain its index for eight control
steps, and recompute that component's commands at every step. Finished environments
release their commitment. Component indices are learned and need not have a fixed
physical interpretation. The dwell reduces frequent switching but does not
establish consistency of an entire trajectory. Exploration noise remains a
separate 0.1 standard deviation; rollout actions are not samples from the fitted
mixture density. Deterministic evaluation uses the selected component mean.

``Loss/behavior`` reports stateless selected-component MSE, while
``Loss/mixture_nll``, ``Loss/mixture_mode_entropy`` and
``Loss/mixture_max_weight`` diagnose the density fit and component utilization.
``Loss/mixture_rollout_switch_rate`` excludes episode boundaries, and
``Loss/mixture_rollout_mode_{i}`` reports actual component occupancy.
Likelihood values are not directly comparable to a Gaussian student's MSE.
Evaluate closed-loop success and mode switching on held-out starts.

Checkpoints retain the usual student/teacher/optimizer entries, but the mixture
student requires its matching architecture on load. Runtime commitment is reset
when loading. Python playback under ``torch.inference_mode()`` supports this state; reset
the policy with episode dones. JIT/ONNX export and PPO mixture
KL are not implemented. Visual history can independently use the existing
``DepthHistoryEncoder`` with observation-manager history and shared frame weights.
