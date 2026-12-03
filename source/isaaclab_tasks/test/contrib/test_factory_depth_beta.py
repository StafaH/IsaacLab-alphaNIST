# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded action likelihoods, gripper decisions, PPO storage and visual deployment."""

import math
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torch.distributions import AffineTransform, Beta, Normal, TransformedDistribution, kl_divergence

from isaaclab_tasks.contrib.nist.config.agents.ppo import SharedDecoderPPO
from isaaclab_tasks.contrib.nist.config.agents.state_policy import FactoryDecisionBetaDistribution
from isaaclab_tasks.contrib.nist.config.agents.visual_models import POLICY_BRANCH
from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_beta_likelihood_statistics_and_kl_use_action_units_and_rollout_decision_mask():
    """Compare against independent transformed distributions and known Beta(2,3) moments."""
    caps = torch.arange(2.0, 9.0)
    distribution = FactoryDecisionBetaDistribution(8, tuple(caps.tolist()), init_arm_std=0.5, init_gripper_std=0.7)
    ready = torch.tensor([[True], [False]])
    held = torch.tensor([[-1.0], [1.0]])
    distribution.set_controller_state(ready, held)
    output = torch.zeros(2, 15, requires_grad=True)
    with torch.no_grad():
        output[:, :7] = math.log(math.expm1(1.0))  # alpha=2
        output[:, 7:14] = math.log(math.expm1(2.0))  # beta=3
        output[:, 14] = 0.4
    distribution.update(output)
    reference = TransformedDistribution(
        Beta(torch.full((2, 7), 2.0), torch.full((2, 7), 3.0)), AffineTransform(-caps, 2 * caps)
    )
    grip = Normal(torch.full((2, 1), 0.4), torch.full((2, 1), 0.7))
    actions = distribution.sample()
    assert torch.all(actions[:, :7].abs() < caps)
    assert actions[1, 7] == 1.0
    torch.testing.assert_close(distribution.mean[:, :7], (-caps / 5).expand(2, -1))
    torch.testing.assert_close(distribution.std[:, :7], (0.4 * caps).expand(2, -1))
    torch.testing.assert_close(distribution.std[:, 7], torch.tensor([0.7, 0.0]))
    expected = reference.log_prob(actions[:, :7]).sum(-1) + (grip.log_prob(actions[:, 7:]) * ready).sum(-1)
    torch.testing.assert_close(distribution.log_prob(actions), expected)
    entropy = (Beta(torch.tensor(2.0), torch.tensor(3.0)).entropy() + torch.log(2 * caps)).sum()
    torch.testing.assert_close(distribution.entropy, entropy + (grip.entropy() * ready).sum(-1))
    changed = actions.clone()
    changed[1, 7] += 100.0
    torch.testing.assert_close(distribution.log_prob(changed), distribution.log_prob(actions))
    old = tuple(v.detach().clone() for v in distribution.params)
    new_output = output.detach().clone()
    new_output[:, :7], new_output[:, 7:14] = output.detach()[:, 7:14], output.detach()[:, :7]
    new_output[:, 14] = -0.2
    distribution.set_controller_state(~ready, held)
    distribution.update(new_output)
    expected_kl = 7 * kl_divergence(
        Beta(torch.tensor(2.0), torch.tensor(3.0)), Beta(torch.tensor(3.0), torch.tensor(2.0))
    )
    expected_grip_kl = kl_divergence(grip, Normal(torch.full((2, 1), -0.2), torch.full((2, 1), 0.7)))
    torch.testing.assert_close(
        distribution.kl_divergence(old, distribution.params), expected_kl + (expected_grip_kl * ready).sum(-1)
    )
    distribution.set_controller_state(ready, held)
    distribution.update(output)
    (-distribution.log_prob(actions).mean() - 0.01 * distribution.entropy.mean()).backward()
    assert torch.isfinite(output.grad).all()
    assert output.grad[1, 14] == 0.0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"arm_action_caps": (1.0,) * 6, "init_arm_std": 0.1}, "arm_action_caps"),
        ({"arm_action_caps": (1.0,) * 6 + (float("inf"),), "init_arm_std": 0.1}, "arm_action_caps"),
        ({"arm_action_caps": (1.0,) * 7, "init_arm_std": 1.0}, "init_arm_std"),
    ],
)
def test_beta_rejects_invalid_bounds_or_infeasible_initial_variance(options, message):
    with pytest.raises(ValueError, match=message):
        FactoryDecisionBetaDistribution(8, **options)


def _observations():
    generator = torch.Generator().manual_seed(12)
    obs = TensorDict(
        {
            "proprio": torch.randn(6, 4, generator=generator),
            "policy": torch.randn(6, 4, generator=generator),
            "perception": torch.randn(6, 6, generator=generator),
            "wrist_depth_1": torch.rand(6, 16, 16, 1, generator=generator),
            "wrist_depth_2": torch.rand(6, 16, 16, 1, generator=generator),
        },
        batch_size=[6],
    )
    controller = torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 0.5], [0.0, 0.5], [1.0, 1.0], [0.0, 0.25]])
    obs["proprio"][:, -2:] = controller
    obs["policy"][:, -2:] = 1 - controller  # Raw deployment state must own the decision for both routes.
    return obs


@pytest.fixture(scope="module")
def beta_algorithm():
    torch.manual_seed(42)
    env, runner = resolve_task_config(
        "IsaacContrib-Factory-SharedDecoder-Beta-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    runner.num_steps_per_env = 2
    runner.actor.hidden_dim = 16
    runner.actor.num_blocks = 0
    runner.actor.latent_dim = 8
    for model in [runner.actor.visual_model_cfg, runner.actor.state_model_cfg, runner.critic]:
        model.hidden_dim = 16
        model.num_blocks = 0
    for encoder in runner.actor.visual_model_cfg.encoder_cfg.values():
        encoder.compile = False
        encoder.use_mixed_precision = False
    config = runner.to_dict()
    config["multi_gpu"] = None
    config["algorithm"].update(num_learning_epochs=1, num_mini_batches=2, schedule="fixed")
    algorithm = SharedDecoderPPO.construct_algorithm(
        _observations(), SimpleNamespace(num_envs=6, num_actions=8), config, "cpu"
    )
    return env, algorithm


def test_registered_beta_recipe_trains_through_ppo_and_exports_ready_and_held_actions(beta_algorithm):
    env, algorithm = beta_algorithm
    actor = algorithm.actor
    baseline, _ = resolve_task_config(
        "IsaacContrib-Factory-SharedDecoder-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    for field in ("scene", "events", "terminations", "sim"):
        assert getattr(env, field).to_dict() == getattr(baseline, field).to_dict()
    caps = actor.distribution.caps
    torch.testing.assert_close(caps, torch.tensor([7.0, 7.0, 6.5, 5.5, 10.5, 16.5, 3.15]))
    assert env.actions.gripper_action.control_hz == 1.0
    assert not hasattr(env.observations.proprio, "joint_velocity_ratio")
    obs = _observations()
    actor(obs, stochastic_output=True)
    torch.testing.assert_close(actor.output_mean[:, :7], torch.zeros(6, 7))
    torch.testing.assert_close(actor.output_std[:, :7], torch.ones(6, 7))
    before = [p.detach().clone() for p in actor.mlp.parameters()]
    with torch.inference_mode():
        for step in range(2):
            actions = algorithm.act(obs)
            assert torch.all(actions[:, :7].abs() <= caps)
            torch.testing.assert_close(actions[2:, 7], torch.tensor([1.0, -1.0, 1.0, -1.0]))
            algorithm.process_env_step(obs, torch.arange(6.0).add(step), torch.zeros(6), {})
        algorithm.compute_returns(obs)
    assert len(algorithm.storage.distribution_params) == 6
    metrics = algorithm.update()
    assert all(math.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(p, b) for p, b in zip(actor.mlp.parameters(), before))
    for route in (False, True):
        obs[POLICY_BRANCH] = torch.full((6, 1), route)
        torch.testing.assert_close(actor(obs)[2:, 7], torch.tensor([1.0, -1.0, 1.0, -1.0]))
    del obs[POLICY_BRANCH]
    expected = actor(obs)
    deployment = obs.select("proprio", "wrist_depth_1", "wrist_depth_2")
    torch.testing.assert_close(actor(deployment), expected)
    script = torch.jit.script(actor.as_jit())
    torch.testing.assert_close(
        script(*(deployment[k] for k in ["proprio", "wrist_depth_1", "wrist_depth_2"])), expected
    )
    assert torch.all(expected[:, :7].abs() <= caps)


def test_beta_visual_onnx_matches_dynamic_batch_and_cooldown(beta_algorithm, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    _, algorithm = beta_algorithm
    actor = algorithm.actor
    model = actor.as_onnx(verbose=False)
    obs = _observations()
    inputs = tuple(obs[k] for k in model.image_groups)
    tensors = (obs["proprio"], *inputs)
    path = tmp_path / "beta.onnx"
    torch.onnx.export(
        model,
        tensors,
        path,
        input_names=model.input_names,
        output_names=model.output_names,
        dynamic_axes={k: {0: "batch"} for k in [*model.input_names, *model.output_names]},
        opset_version=18,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    dynamic = tuple(t[:4] for t in tensors)
    actual = session.run(None, {k: t.numpy() for k, t in zip(model.input_names, dynamic)})[0]
    torch.testing.assert_close(torch.from_numpy(actual), actor(_observations()[:4]), atol=1e-5, rtol=1e-5)
