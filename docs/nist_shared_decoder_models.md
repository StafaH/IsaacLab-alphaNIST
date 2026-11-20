---
orphan: true
---

# Shared-decoder state and visual models

These models build on the [two-wrist depth inputs](nist_depth_training.md).
`SharedDecoderActorCfg` and `SharedDecoderCriticCfg` live in
`isaaclab_tasks.contrib.nist.config.agents.shared_decoder_cfg`.

The intended observation sets are:

| Set | Groups |
| --- | --- |
| `actor` | `proprio`, `wrist_depth_1`, `wrist_depth_2` |
| `state_actor` | `policy`, `perception` |
| `critic` | `policy`, `perception`, `proprio` |

The visual encoder combines the wrist CNN outputs with proprioception. The state
encoder uses privileged state and flat geometry. Both produce a normalized
64-dimensional latent. One shared 256-wide, two-block decoder consumes the selected
latent together with proprioception and produces the action distribution parameters.
Both branches are trainable from scratch; no pretrained teacher is required.

During training, a `shared_decoder_branch` observation of shape `[N, 1]` selects
vision (`0`) or state (`1`) independently for each environment. The privileged critic
selects the corresponding value head. The collector is responsible for keeping the
branch fixed over an episode and retaining its behavior likelihood and branch label.
The [shared-decoder PPO recipe](nist_shared_decoder_training.md) implements that
collection/update contract and adds a latent-alignment loss.

Without the branch field, the actor runs only the visual path and needs no privileged
observations. `actor.as_jit()` returns a scriptable deployment module whose inputs are
`(proprio, wrist_depth_1, wrist_depth_2)`. `actor.as_onnx()` provides the same computation
and exporter metadata. Both omit the privileged encoder and return requested actions;
the task's controller applies its configured physical limits. Export currently supports
exactly two image groups and the default Gaussian distribution. Controller-aware
distribution setup and deployment gripper handling belong to the later task recipe.

This architecture follows the [November 8 reference run](https://wandb.ai/nvr-srl/factory-shared-decoder-ppo/runs/1e56390d).
The requested single-channel image contract differs from the personal source's
depth-plus-validity input. This addition does not claim compatibility with old
two-channel checkpoints or exact reproduction of the historical run.
