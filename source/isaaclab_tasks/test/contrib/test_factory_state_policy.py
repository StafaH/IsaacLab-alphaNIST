# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State PPO likelihood, normalization, storage, and requested-inference contracts."""

import math

import onnx
import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch.distributions import Normal

from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
from isaaclab_tasks.contrib.nist.config.agents.state_policy import (
    FactoryDecisionHeteroscedasticDistribution,
    FactoryStateDecisionActor,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _models():
    """Use the reference input schema with small backbones for policy-contract tests."""
    obs = TensorDict({"policy": torch.randn(4, 159), "perception": torch.randn(4, 2304)}, batch_size=[4])
    obs["policy"][:, -2:] = torch.tensor([[0.0, 0.0], [1.0, 0.5], [1.0, 0.0], [0.0, 0.5]])
    groups = {"actor": ["policy", "perception"], "critic": ["policy", "perception"]}
    config = dict(
        hidden_dim=16,
        num_blocks=1,
        obs_normalization=True,
        encoder_cfg={
            "perception": {
                "class_name": "isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder",
                "hidden_dims": [16],
                "output_dim": 8,
            }
        },
    )
    actor = FactoryStateDecisionActor(
        obs,
        groups,
        "actor",
        8,
        **config,
        distribution_cfg={
            "class_name": (
                "isaaclab_tasks.contrib.nist.config.agents.state_policy:FactoryDecisionHeteroscedasticDistribution"
            )
        },
    )
    critic = SimBaModel(obs, groups, "critic", 1, **config)
    return actor, critic, obs


def test_gaussian_cooldown_removes_gripper_likelihood_and_uses_rollout_mask_for_kl() -> None:
    """Unavailable gripper outputs carry no policy gradient; KL uses old acceptance flags."""
    distribution = FactoryDecisionHeteroscedasticDistribution(8)
    output = torch.zeros(2, 15, requires_grad=True)
    ready = torch.tensor([[True], [False]])
    distribution.set_controller_state(ready, torch.ones(2, 1))
    distribution.update(output)
    requested = torch.full((2, 8), 0.5)
    reference = Normal(torch.zeros(2, 8), torch.ones(2, 8))
    expected = reference.log_prob(requested).sum(-1)
    expected[1] -= reference.log_prob(requested)[1, 7]
    torch.testing.assert_close(distribution.log_prob(requested), expected)
    torch.testing.assert_close(distribution.entropy, torch.tensor([8.0, 7.0]) * (0.5 * math.log(2 * math.pi * math.e)))
    assert distribution.sample()[1, 7] == 1.0
    (-distribution.log_prob(requested).sum()).backward()
    assert output.grad[1, 14] == 0.0
    assert output.grad[0, 14] != 0.0
    old = tuple(value.detach().clone() for value in distribution.params)
    changed = output.detach().clone()
    changed[:, 14] = 2.0
    distribution.set_controller_state(~ready, -torch.ones(2, 1))
    distribution.update(changed)
    torch.testing.assert_close(distribution.kl_divergence(old, distribution.params), torch.tensor([2.0, 0.0]))
    changed[:, 7:9] = torch.tensor([-20.0, 20.0])
    distribution.update(changed)
    torch.testing.assert_close(distribution.std[:, :2], torch.tensor([[0.05, 2.0], [0.05, 2.0]]))


def test_state_actor_export_retains_unbounded_means_and_cooldown_after_normalization(tmp_path) -> None:
    """Raw controller flags survive normalization; export holds cooldown commands without clipping."""
    actor, _, obs = _models()
    actor.update_normalization(obs)
    actor.eval()
    with torch.no_grad():
        projection = actor.mlp[-1]
        projection.bias[:7].fill_(100.0)
        projection.bias[14] = -2.7
        requested = actor(obs)
    assert requested[1, 7] == 1.0 and requested[3, 7] == -1.0
    expected = torch.tensor([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, -2.7]).repeat(4, 1)
    expected[1, 7], expected[3, 7] = 1.0, -1.0
    torch.testing.assert_close(requested, expected)
    scripted = torch.jit.script(actor.as_jit())
    torch.testing.assert_close(scripted(obs["policy"], obs["perception"]), expected)
    exported = actor.as_onnx()
    torch.testing.assert_close(exported(obs["policy"], obs["perception"]), expected)
    path = tmp_path / "state_policy.onnx"
    torch.onnx.export(
        exported,
        exported.get_dummy_inputs(),
        path,
        input_names=exported.input_names,
        output_names=exported.output_names,
        dynamic_axes={"policy": {0: "batch"}, "perception": {0: "batch"}, "actions": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))


def test_state_actor_ppo_update_retains_controller_state_in_shuffled_minibatches() -> None:
    """The pinned PPO storage accepts distribution metadata and trains with finite losses."""
    actor, critic, obs = _models()
    # Exercise normalization before the controller flags are consumed by actor.forward.
    actor.update_normalization(obs)
    critic.update_normalization(obs)
    storage = RolloutStorage("rl", 4, 2, obs, [8], device="cpu")
    algorithm = PPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2, device="cpu")
    shuffled = obs[torch.tensor([3, 0, 2, 1])]
    with torch.no_grad():
        actions = actor(shuffled, stochastic_output=True)
        previous = actor.get_output_log_prob(actions).clone()
        actor(shuffled, stochastic_output=True)
        torch.testing.assert_close(actor.get_output_log_prob(actions), previous)
        for _ in range(2):
            algorithm.act(obs)
            algorithm.process_env_step(obs, torch.arange(4, dtype=torch.float32), torch.zeros(4), {})
        algorithm.compute_returns(obs)
    before = actor.mlp[-1].weight.detach().clone()
    metrics = algorithm.update()
    assert all(math.isfinite(value) for value in metrics.values())
    assert not torch.equal(actor.mlp[-1].weight, before)
