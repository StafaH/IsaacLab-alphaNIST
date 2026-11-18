Added
^^^^^

* Added ``Isaac-Reach-Franka-Precise`` with joint-position control, shared tool-frame observations and rewards,
  bounded additive arm resets, and 2.5 mm / 1 degree low-speed success held for 0.2 seconds on Newton and PhysX.
  The additional observations require training a new policy; existing Reach tasks and checkpoints were unchanged.
  Added an optional orientation gate for fine-position reward shaping without changing success tolerances.

Changed
^^^^^^^

* Tightened the default precise Franka Reach success tolerances from 5 mm / 2 degrees
  to 2.5 mm / 1 degree. To reproduce the former criterion, set
  ``commands.ee_pose.position_success_threshold`` to ``0.005`` [m] and
  ``commands.ee_pose.orientation_success_threshold`` to ``0.03490658503988659`` [rad].
  The speed limits and 0.2-second hold were retained.
