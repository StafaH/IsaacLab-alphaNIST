---
orphan: true
---

# Two-wrist AlphaNIST depth PPO

Train a visual actor from scratch with the full Factory variant task. The `alphanist`
extra supplies the existing shared camera-configuration dependencies:

```bash
uv run --extra alphanist isaaclab train --task IsaacContrib-Factory-Variant-Depth-Franka \
    --rl_library rsl_rl --num_envs 16 --max_iterations 1000 --logger tensorboard
```

The actor receives joint-position/action history and two calibrated 128×128 wrist-depth
images. Each image has one channel: depth divided by 2 meters, with non-finite values
and depths outside 0.05–2 meters replaced by zero. No validity-mask channel is appended.
Each view has its own spatial-softmax CNN. The critic receives privileged state and
geometry; the actor does not.

This opt-in task preserves vanilla Factory variant resets, control, rewards and success.
Newton/MuJoCo Warp with the Newton Warp camera renderer is the default configuration.
The 16-environment default is a starting point for checking camera memory use, not a
training-capacity recommendation. Larger runs should be sized after a smoke run.

Shared-decoder PPO and controller-aware experiment settings are separate additions.
The direct actor supports playback from its checkpoint. SimBa export currently supports
one encoded observation group, so playback reports that export is unavailable and continues.
Standalone two-view export is not included here.
