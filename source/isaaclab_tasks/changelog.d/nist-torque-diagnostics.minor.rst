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
