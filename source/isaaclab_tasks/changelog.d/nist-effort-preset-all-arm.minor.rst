Added
^^^^^

* Added an ``all_arm`` preset to
  :class:`~isaaclab_tasks.contrib.nist.factory_presets.JointEffortNamesCfg`, selecting every
  actuated arm joint for the ``joint_effort`` penalty. The Franka ``default`` exempts
  ``panda_joint7``, which is also the joint with the highest velocity-limit utilization and the
  largest ``stiffness * scale`` relative to its effort limit, so whether the exemption helps or
  hurts is worth measuring. Select it with
  ``env.rewards.joint_effort.params.asset_cfg.joint_names=all_arm``; ``default`` is unchanged.
