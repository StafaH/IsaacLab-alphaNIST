Added
^^^^^

* Added ``IsaacContrib-Reach-Franka-NIST`` with NIST arm dynamics and gravity handling,
  held relative commands, rotation-6D goals, state/action history, strict settled success,
  physical pose-error diagnostics, an optional privileged critic, and MLP/SimBa
  Gaussian and Beta PPO presets.

Changed
^^^^^^^

* Tightened the default NIST Reach success tolerances to 2.5 mm and 1 degree.
  To reproduce the former criterion, set ``commands.ee_pose.position_success_threshold``
  to ``0.005`` [m] and ``commands.ee_pose.orientation_success_threshold`` to
  ``0.03490658503988659`` [rad]. The speed limits and 0.2-second hold were retained.
