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
