* Added concurrent on-policy state/visual PPO with episode-level branch routing,
  branch-conditioned returns, distributed branch-balanced updates, frozen latent
  alignment targets and resumable guidance schedules for the two-wrist Factory task.
* Consolidated visual models, configurations, PPO implementations, tests and depth training documentation in their existing owners.
* Used shipped RSL-RL PPO timeout bootstrapping and the existing depth environment with final-observation computation disabled.
