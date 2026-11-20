---
orphan: true
---

# Shared-decoder AlphaNIST PPO

Train both branches from scratch using the vanilla full-range variant task:

```bash
uv run isaaclab train --task IsaacContrib-Factory-SharedDecoder-Franka \
    --rl_library rsl_rl --num_envs 16 --max_iterations 50000 --logger tensorboard
```

For a local smoke run, reduce `--num_envs` to 4 and `--max_iterations` to 2.
Reset-bank generation still runs before learning; this command uses the task's full
default bank. Size larger runs after checking camera/rollout memory use.

The actor uses [two single-channel wrist-depth images](nist_depth_training.md) and
proprioception, or privileged state and geometry, through the
[shared-decoder models](nist_shared_decoder_models.md). Both paths learn through PPO
from their own trajectories. A branch is sampled at each episode boundary and stays
fixed until that episode ends. Stored actions retain the generating branch's original
log probabilities; updates do not relabel visual trajectories as state trajectories.
The privileged critic selects a separate value head for each branch.

## Guidance and alignment

Defaults are state-episode probability 0.5 until update 5,000, followed by cosine
decay to zero at update 35,000. Ongoing state episodes finish normally. The probability
of new state episodes and the actual fraction of state-controlled rollout steps are
logged separately.

The PPO policy, value and entropy objectives use branch means. The visual branch has
weight 1; the state branch has weight `current_probability / initial_probability`.
These weights are normalized over branches represented in the minibatch. Advantages
are normalized separately per branch. Counts and statistics are global in distributed
training, so ranks with no local examples of a branch still participate correctly.
Adaptive learning rates use the larger of the two global mean KL divergences.

An additional alignment loss trains the visual encoder to match a detached state
embedding captured at rollout time, over observations from both branches. Targets
stay fixed throughout the PPO epochs; this loss does not update the state encoder or
the shared action decoder. Normalization statistics are committed after each update.

The default alignment coefficient is constant at 0.1. Example overrides:

```bash
# Shared decoder without alignment
agent.algorithm.alignment_coef=0.0

# Decay alignment with the same cosine weight as guidance
agent.algorithm.alignment_decay=true

# Optionally clamp the state-guidance curve at 10%
agent.algorithm.state_rollout_prob_floor=0.1
```

Append the desired override to the training command. The default has no guidance
floor. Setting `state_rollout_prob_final=0.1` instead changes the cosine endpoint and
therefore changes the whole decay curve. A reset-sampling mixture such as 20% uniform
cell coverage is a separate task feature.

## Resume and visual-only evaluation

Use the standard runner's checkpoint options:

```bash
uv run isaaclab train --task IsaacContrib-Factory-SharedDecoder-Franka \
    --rl_library rsl_rl --num_envs 16 --checkpoint '<path-to-model_1000.pt>'

uv run isaaclab play --task IsaacContrib-Factory-SharedDecoder-Franka \
    --rl_library rsl_rl --num_envs 4 --checkpoint '<path-to-model.pt>'
```

Checkpoints retain models, optimizer state and completed schedule updates. The
simulator and episode-routing state start fresh when restarting a process; resume is
not a bitwise continuation of the same episodes. Evaluation omits branch metadata and
uses only the visual actor, even though the simulator can still compute privileged
observations. Exported TorchScript/ONNX actors require no privileged inputs.

The registered task enables terminal observations so time-limit bootstrapping uses the
terminal state and the branch that generated the transition. For other environments
that omit terminal observations, the algorithm preserves the pinned PPO fallback of
bootstrapping from the stored pre-step value.

This minimal recipe uses ordinary Gaussian exploration and vanilla task controls,
rewards, resets and success. It is not an exact replay of the November run. Controller-
aware exploration, reset augmentation and historical-bank reproduction belong to the
later experiment recipe. Recurrent policies, RND, PPO symmetry augmentation and
`torch.compile` are unsupported here. Simulator reset augmentation is distinct from
PPO symmetry augmentation.
