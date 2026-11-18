Added
^^^^^

* Added decision-aware arm exploration and gripper cooldown masking, matching
  capped export behavior, controller observations, and accepted-switch rewards.
  Existing Factory task defaults were preserved; the new policy head requires
  a new checkpoint and controller-state observations during deployment.
