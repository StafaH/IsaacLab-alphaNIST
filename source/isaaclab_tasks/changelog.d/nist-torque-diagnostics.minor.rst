Added
^^^^^

* Added :class:`~isaaclab_tasks.contrib.nist.mdp.log_joint_torque_stats`, a diagnostic event term that
  reports per-joint actuator torque to ``extras["log"]`` without contributing to the MDP. It logs
  ``Torque/rms_<joint>``, ``Torque/sat_frac_<joint>`` (the fraction of environments whose commanded torque
  was clipped by the effort limit), and ``Torque/rms_applied_all`` / ``Torque/rms_computed_all``. The
  ``joint_effort`` reward reduces torque to ``sum(tau^2)`` before logging, which hides both the per-joint
  distribution and any effort-limit saturation; this term exposes them. It is registered on
  ``IsaacContrib-Factory-Franka`` and ``IsaacContrib-Factory-Variant-Franka`` as a global ``interval`` event
  so it runs once per environment step, and it covers every joint, including those the ``joint_effort``
  penalty excludes.
* Added :class:`~isaaclab_tasks.contrib.nist.mdp.log_joint_velocity_stats`, the companion diagnostic
  for joint velocity. It logs ``JointVel/rms_<joint>``, ``JointVel/util_<joint>`` (that RMS as a
  fraction of the joint's soft velocity limit) and ``JointVel/frac_over_limit_<joint>`` and
  ``JointVel/max_util_<joint>`` (the worst single environment, which the environment-averaged
  metrics hide), measured against the same :attr:`~isaaclab.assets.ArticulationData.soft_joint_vel_limits` the ``abnormal``
  termination uses. The termination reports one boolean per environment, so the joint responsible
  for it was not otherwise observable.
* Added :class:`~isaaclab_tasks.contrib.nist.mdp.log_action_stats`, the companion diagnostic for
  policy actions. It logs ``Action/rms_<i>`` and ``Action/max_abs_<i>`` per action-vector index.
  The ``action_l2`` reward reduces the action to ``sum(a^2)`` over the whole vector, which hides
  the per-joint distribution -- and that distribution is what determines which joint saturates
  first, since the torque an action demands is ``stiffness * scale * action`` and both gains and
  scale differ per joint.
