Added
^^^^^

* Added decision-aware bounded Beta arm exploration with a Gaussian gripper,
  calibrated initial variance, cooldown masking and matching deterministic export.
* Added a four-asset rod/peg task with early-handoff and supervision-floor PPO
  presets, checked per-rank endpoint-bank loading and documented external artifacts.
  Existing full-NIST task defaults were preserved. The Beta policy used a different
  head interpretation from the Gaussian policy and required its own checkpoint.
* Included declared agent-only presets in RL help and the environment catalog,
  while keeping simple-agent help restricted to environment presets.
