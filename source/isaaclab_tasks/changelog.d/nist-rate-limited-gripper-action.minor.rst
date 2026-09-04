Added
^^^^^

* Added :class:`~isaaclab_tasks.contrib.nist.mdp.RateLimitedBinaryJointPositionAction` /
  :class:`~isaaclab_tasks.contrib.nist.mdp.RateLimitedBinaryJointPositionActionCfg`, which wrap
  :class:`~isaaclab.envs.mdp.actions.binary_joint_actions.BinaryJointPositionAction` to only accept a new
  target from the policy at a configured ``control_hz``, holding the previous command in between. This lets
  the Franka gripper action term for ``IsaacContrib-Factory-Franka`` and ``IsaacContrib-Factory-Variant-Franka``
  be trained and evaluated under the same gripper target-update rate as real hardware (e.g. via
  ``env.actions.gripper_action.control_hz=2.0``). The default ``control_hz=inf`` preserves prior behavior.
