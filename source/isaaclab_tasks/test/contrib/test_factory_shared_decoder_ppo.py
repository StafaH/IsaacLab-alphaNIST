# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""On-policy routing, alignment, returns and distributed shared-decoder PPO."""

import copy
import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_shared_decoder_cfg import FactorySharedDecoderPPORunnerCfg
from isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models import POLICY_BRANCH
from isaaclab_tasks.contrib.nist.config.agents.shared_decoder_ppo import STATE_LATENT_TARGET, SharedDecoderPPO
from isaaclab_tasks.utils import resolve_task_config

pytestmark = pytest.mark.kitless


def _observations(num_envs=6, step=0):
    generator = torch.Generator().manual_seed(100 + step)
    return TensorDict(
        {
            "proprio": torch.randn(num_envs, 4, generator=generator),
            "wrist_depth_1": torch.rand(num_envs, 16, 16, 1, generator=generator),
            "wrist_depth_2": torch.rand(num_envs, 16, 16, 1, generator=generator),
            "policy": torch.randn(num_envs, 4, generator=generator),
            "perception": torch.randn(num_envs, 6, generator=generator),
        },
        batch_size=[num_envs],
    )


def _algorithm(num_envs=6, steps=2, initial=None, multi_gpu=None, state_std=False, **options):
    """Use the actual runner's construction path, with small networks for CPU checks."""
    torch.manual_seed(42)
    runner = FactorySharedDecoderPPORunnerCfg()
    if state_std:
        from isaaclab_tasks.contrib.nist.config.ppo_sweep import _agent

        runner = _agent("StateGuidedDepth", state_std=True)
    runner.num_steps_per_env = steps
    runner.actor.latent_dim = 8
    runner.actor.hidden_dim = 16
    runner.actor.num_blocks = 1
    for cfg in (runner.actor.visual_model_cfg, runner.actor.state_model_cfg, runner.critic):
        cfg.hidden_dim = 16
        cfg.num_blocks = 0
        cfg.norm = False
    cfg = runner.to_dict()
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1, schedule="fixed", **options)
    cfg["multi_gpu"] = multi_gpu
    obs = _observations(num_envs) if initial is None else initial
    env = SimpleNamespace(num_envs=num_envs, num_actions=8)
    return SharedDecoderPPO.construct_algorithm(obs, env, cfg, "cpu"), obs


def _collect(algorithm, obs):
    with torch.inference_mode():
        for step in range(algorithm.storage.num_transitions_per_env):
            algorithm.act(obs)
            obs = _observations(obs.batch_size[0], step + 1)
            algorithm.process_env_step(
                obs, torch.arange(obs.batch_size[0]).float() + step, torch.zeros(obs.batch_size), {}
            )
        algorithm.compute_returns(obs)
    return obs


def test_episode_routes_likelihoods_and_frozen_targets_survive_storage_shuffling():
    algorithm, obs = _algorithm(state_rollout_prob=1.0, schedule_start=0, schedule_end=1)
    expected = []
    with torch.inference_mode():
        for step in range(2):
            actions = algorithm.act(obs)
            transition = algorithm.transition
            branch = transition.observations[POLICY_BRANCH]
            expected_branch = torch.ones(6, 1, dtype=torch.bool)
            if step:
                expected_branch[:2] = False
            torch.testing.assert_close(branch, expected_branch)
            mean, std = transition.distribution_params
            likelihood = torch.distributions.Normal(mean, std).log_prob(actions).sum(-1)
            torch.testing.assert_close(transition.actions_log_prob, likelihood)
            assert POLICY_BRANCH not in obs and STATE_LATENT_TARGET not in obs
            target = transition.observations[STATE_LATENT_TARGET].clone()
            expected.append((branch.clone(), target, obs["policy"].clone()))
            # Shift guidance to vision, but only completed episodes may change branch.
            algorithm.schedule_updates = 1
            dones = torch.tensor([True, True, False, False, False, False]) if step == 0 else torch.zeros(6).bool()
            obs = _observations(6, step + 1)
            algorithm.process_env_step(obs, torch.zeros(6), dones, {})
    branch, targets, policies = zip(*expected, strict=True)
    torch.testing.assert_close(algorithm.storage.observations[POLICY_BRANCH], torch.stack(branch))
    torch.testing.assert_close(algorithm.storage.observations[STATE_LATENT_TARGET], torch.stack(targets))
    with torch.no_grad():
        for parameter in algorithm.actor.state_encoder.parameters():
            parameter.add_(1)
    for batch in algorithm.storage.mini_batch_generator(2, 1):
        for policy, sample_branch, target in zip(
            batch.observations["policy"], batch.observations[POLICY_BRANCH], batch.observations[STATE_LATENT_TARGET]
        ):
            matches = (torch.stack(policies).flatten(0, 1) == policy).all(-1)
            assert matches.sum() == 1
            torch.testing.assert_close(torch.stack(branch).flatten(0, 1)[matches][0], sample_branch)
            torch.testing.assert_close(torch.stack(targets).flatten(0, 1)[matches][0], target)
    assert not algorithm.storage.observations[STATE_LATENT_TARGET].requires_grad


@pytest.mark.parametrize("terminal_observation", [True, False])
def test_timeout_bootstrap_uses_old_branch_and_terminal_state_when_available(terminal_observation):
    algorithm, obs = _algorithm(
        num_envs=3, state_rollout_prob=1.0, schedule_start=0, schedule_end=1, gamma=0.9, lam=1.0
    )
    # Build an analytic critic V_visual = 2 + x; V_state = 5 + 2*x.
    critic = algorithm.critic
    critic.obs_normalizer = torch.nn.Identity()
    critic.obs_normalization = False
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.mlp[0].weight[0, 0] = 1
        critic.mlp[-1].weight[:, 0] = torch.tensor([1, 2])
        critic.mlp[-1].bias.copy_(torch.tensor([2, 5]))
    obs["policy"][:, 0] = 1
    with torch.inference_mode():
        algorithm.act(obs)
        algorithm.schedule_updates = 1
        reset_obs = obs.clone()
        reset_obs["policy"][0, 0] = 100
        extras = {"time_outs": torch.tensor([True, False, False])}
        if terminal_observation:
            terminal = obs.clone()
            terminal["policy"][0, 0] = 3
            # Solver failures terminate without a bootstrap; their pre-reset state may be invalid.
            for value in terminal.values():
                value[2] = float("nan")
            extras["final_obs"] = terminal.to_dict()
        algorithm.process_env_step(reset_obs, torch.ones(3), torch.tensor([True, False, True]), extras)
        algorithm.act(reset_obs)
        # With no timeouts, no terminal state is needed, even when all final observations are invalid.
        extras = {}
        if terminal_observation:
            extras = {"time_outs": torch.zeros(3).bool(), "final_obs": {k: v * float("nan") for k, v in obs.items()}}
        algorithm.process_env_step(obs, torch.full((3,), 2.0), torch.ones(3).bool(), extras)
        algorithm.compute_returns(obs)
    bootstrap = 11.0 if terminal_observation else 7.0
    torch.testing.assert_close(algorithm.storage.returns[:, 0, 0], torch.tensor([1 + 0.9 * bootstrap, 2.0]))
    torch.testing.assert_close(algorithm.storage.returns[:, 1, 0], torch.tensor([2.8, 2.0]))
    torch.testing.assert_close(algorithm.storage.returns[:, 2, 0], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(algorithm.storage.values[:, 0, 0], torch.tensor([7.0, 102.0]))


def test_alignment_uses_rollout_targets_and_updates_only_visual_encoder(tmp_path):
    algorithm, obs = _algorithm(
        state_rollout_prob=0.0,
        value_loss_coef=0.0,
        entropy_coef=0.0,
        alignment_coef=0.1,
        debug_numerics_dir=str(tmp_path),
    )
    _collect(algorithm, obs)
    algorithm.storage.advantages = torch.zeros_like(algorithm.storage.advantages)
    targets = algorithm.storage.observations[STATE_LATENT_TARGET].clone()
    # A moving state encoder must not change the targets for these PPO epochs.
    with torch.no_grad():
        algorithm.actor.state_encoder.mlp[-1].bias.add_(torch.arange(8).float())
    before = copy.deepcopy(algorithm.actor.state_dict())
    routed = algorithm.storage.observations.flatten(0, 1)
    algorithm.actor(routed)
    expected = (algorithm.actor.visual_latent - targets.flatten(0, 1)).square().mean().item()
    losses = algorithm.update()
    assert losses["latent_alignment"] == pytest.approx(expected, rel=1e-6)
    torch.testing.assert_close(algorithm.storage.observations[STATE_LATENT_TARGET], targets)
    after = algorithm.actor.state_dict()
    visual_changed = False
    for name, parameter in algorithm.actor.named_parameters():
        if name.startswith("visual_encoder."):
            visual_changed |= not torch.equal(before[name], parameter)
        else:
            torch.testing.assert_close(after[name], before[name], rtol=0, atol=0)
    assert visual_changed


@pytest.mark.parametrize("floor,decay", [(None, False), (0.1, True)])
def test_schedule_checkpoint_resume_preserves_progress_and_optional_floor(floor, decay, tmp_path):
    options = dict(schedule_start=1, schedule_end=3, state_rollout_prob_floor=floor, alignment_decay=decay)
    algorithm, obs = _algorithm(**options)
    for _ in range(2):
        obs = _collect(algorithm, obs)
        algorithm.update()
    assert algorithm.state_rollout_prob == pytest.approx(0.25)
    path = tmp_path / "algorithm.pt"
    torch.save(algorithm.save(), path)
    saved = torch.load(path, weights_only=False)
    restored, obs = _algorithm(**options)
    assert restored.load(saved)
    assert restored.schedule_updates == 2
    assert restored.state_rollout_prob == pytest.approx(0.25)
    assert restored.optimizer.state_dict()["state"]
    _collect(restored, obs)
    metrics = restored.update()
    assert metrics["alignment_weight"] == pytest.approx(0.05 if decay else 0.1)
    assert restored.state_rollout_prob == pytest.approx(0.0 if floor is None else floor)
    fresh, _ = _algorithm(**options)
    assert not fresh.load(saved, load_cfg={"actor": True, "iteration": False})
    assert fresh.schedule_updates == 0


def test_single_sample_branch_advantage_normalization_stays_finite():
    algorithm, obs = _algorithm(num_envs=1, steps=1, state_rollout_prob=1.0, normalize_advantage_per_mini_batch=True)
    _collect(algorithm, obs)
    metrics = algorithm.update()
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics["state_rollout_fraction"] == 1.0


@pytest.mark.parametrize("source", ["rollout", "terminal", "gradient"])
def test_numerical_diagnostics_locate_first_invalid_boundary(source, tmp_path, caplog):
    algorithm, obs = _algorithm(debug_numerics_dir=str(tmp_path))
    if source == "rollout":
        obs["policy"][2, 0] = float("nan")
        with pytest.raises(FloatingPointError, match="rollout_observations"):
            algorithm.act(obs)
    elif source == "terminal":
        with torch.inference_mode():
            algorithm.act(obs)
            terminal = obs.clone()
            terminal["policy"][2, 0] = float("nan")
            dones = torch.tensor([False, False, True, False, False, False])
            extras = {"final_obs": terminal.to_dict(), "time_outs": dones.clone()}
            with pytest.raises(FloatingPointError, match="forward_input.critic"):
                algorithm.process_env_step(obs, torch.ones(6), dones, extras)
    else:
        _collect(algorithm, obs)
        next(algorithm.actor.parameters()).register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        with pytest.raises(FloatingPointError, match="gradients_before_reduce"):
            algorithm.update()
    saved = torch.load(next(tmp_path.glob("first-nonfinite-rank*.pt")), weights_only=False)
    assert "ALPHANIST_FIRST_NONFINITE" in caplog.text
    assert saved["report"]["iteration"] == 0
    assert saved["report"]["invalid"]
    if source == "terminal":
        assert saved["report"]["phase"] == "timeout_bootstrap"
        assert saved["samples"]["policy"].isfinite().all()
        assert not saved["samples"]["terminal.policy"].isfinite().all()
        assert saved["samples"]["time_outs"].all()
        assert saved["samples"]["timeout_env_ids"].tolist() == [2]
    elif source == "rollout":
        assert saved["report"]["sample_rows"] == [2]


@pytest.mark.parametrize("std_output", [-20.0, 20.0])
def test_state_dependent_std_ppo_update_stays_finite_at_exploration_bounds(std_output):
    algorithm, obs = _algorithm(state_std=True, alignment_coef=0.0)
    projection = next(
        layer for layer in reversed(list(algorithm.actor.mlp.modules())) if isinstance(layer, torch.nn.Linear)
    )
    with torch.no_grad():
        projection.weight.zero_()
        projection.bias.zero_()
        algorithm.actor.distribution.init_mlp_weights(algorithm.actor.mlp)
    _collect(algorithm, obs)
    # Center actions are valid samples under the stored behavior policy. A collapsed
    # variance makes their likelihood ratio overflow even when PPO clips the loss.
    storage = algorithm.storage
    storage.actions.zero_()
    mean, std = storage.distribution_params
    storage.actions_log_prob.copy_(
        torch.distributions.Normal(mean, std).log_prob(storage.actions).sum(-1, keepdim=True)
    )
    storage.advantages = torch.ones_like(storage.advantages)
    with torch.no_grad():
        projection.bias[8:].fill_(std_output)
    metrics = algorithm.update()
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert all(parameter.isfinite().all() for parameter in algorithm.actor.parameters())
    assert all(parameter.grad is None or parameter.grad.isfinite().all() for parameter in algorithm.actor.parameters())
    with torch.inference_mode():
        assert algorithm.act(obs).isfinite().all()


@pytest.mark.parametrize(
    "task", ["IsaacContrib-Factory-SharedDecoder-Franka", "IsaacContrib-Factory-Sweep-StateGuidedDepth-C1-A1-S1-Franka"]
)
def test_registered_shared_recipe_exposes_terminal_observations(task):
    from isaaclab_tasks.contrib.nist.config import ppo_sweep

    if "Sweep" in task:
        ppo_sweep.register()
    env, runner = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    assert env.compute_final_obs
    # Exercise construction using the resolved launch configuration, not a duplicate runner fixture.
    runner.num_steps_per_env = 1
    cfg = runner.to_dict()
    cfg["multi_gpu"] = None
    algorithm = SharedDecoderPPO.construct_algorithm(
        _observations(2), SimpleNamespace(num_envs=2, num_actions=8), cfg, "cpu"
    )
    with torch.inference_mode():
        assert algorithm.act(_observations(2)).shape == (2, 8)


def _distributed_worker(rank, directory, init_uri):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init_uri, rank=rank, world_size=2, timeout=datetime.timedelta(seconds=60)
    )
    try:
        for name, seeds, per_batch in (("skewed", (6, 1), False), ("visual", (6, 8), True)):
            initial = _observations(6)[rank * 3 : (rank + 1) * 3]
            algorithm, obs = _algorithm(
                num_envs=3,
                initial=initial,
                multi_gpu={"global_rank": rank, "world_size": 2},
                optimizer="sgd",
                learning_rate=1e-3,
                max_grad_norm=1e6,
                normalize_advantage_per_mini_batch=per_batch,
            )
            initial_state = copy.deepcopy(algorithm.save())
            torch.manual_seed(seeds[rank])
            with torch.inference_mode():
                for step in range(2):
                    algorithm.act(obs)
                    obs = _observations(6, step + 1)[rank * 3 : (rank + 1) * 3]
                    reward = torch.arange(rank * 3, (rank + 1) * 3).float() + step
                    algorithm.process_env_step(obs, reward, torch.zeros(3).bool(), {})
                algorithm.compute_returns(obs)
            st = algorithm.storage
            data = {
                key: getattr(st, key).clone()
                for key in (
                    "observations",
                    "rewards",
                    "actions",
                    "dones",
                    "values",
                    "returns",
                    "advantages",
                    "actions_log_prob",
                )
            }
            data["distribution_params"] = tuple(value.clone() for value in st.distribution_params)
            metrics = algorithm.update()
            torch.save(
                {"initial": initial_state, "data": data, "final": algorithm.save(), "metrics": metrics},
                Path(directory) / f"{name}-{rank}.pt",
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires CPU distributed collectives")
def test_two_rank_update_matches_joint_batch_with_missing_local_and_global_branches(tmp_path):
    mp.spawn(_distributed_worker, args=(str(tmp_path), (tmp_path / "gloo").as_uri()), nprocs=2, join=True)
    for name, per_batch in (("skewed", False), ("visual", True)):
        ranks = [torch.load(tmp_path / f"{name}-{rank}.pt", weights_only=False) for rank in range(2)]
        reference, _ = _algorithm(
            optimizer="sgd", learning_rate=1e-3, max_grad_norm=1e6, normalize_advantage_per_mini_batch=per_batch
        )
        reference.load(ranks[0]["initial"])
        st = reference.storage
        for key in ranks[0]["data"]:
            if key == "distribution_params":
                st.distribution_params = tuple(
                    torch.cat(values, dim=1)
                    for values in zip(ranks[0]["data"][key], ranks[1]["data"][key], strict=True)
                )
            else:
                getattr(st, key).copy_(torch.cat([rank["data"][key] for rank in ranks], dim=1))
        branch = st.observations[POLICY_BRANCH]
        if name == "skewed":
            assert not branch[:, :3].any()  # Rank zero has no state samples.
            assert branch.sum() == 4  # Globally 4 state and 8 visual transitions.
            raw_advantages = st.returns - st.values
            for selected in (False, True):
                values = raw_advantages[branch == selected]
                expected = (values - values.mean()) / (values.std() + 1e-8)
                torch.testing.assert_close(st.advantages[branch == selected], expected, rtol=1e-5, atol=1e-6)
        else:
            assert not branch.any()  # No rank has state samples.
        for step in range(2):
            obs = _observations(6, step + 1)
            reference.actor.accumulate_normalization(obs)
            reference.critic.accumulate_normalization(obs)
        st.step = 2
        expected = reference.update()
        for rank in ranks:
            for key in ("actor_state_dict", "critic_state_dict"):
                for field, value in reference.save()[key].items():
                    torch.testing.assert_close(rank["final"][key][field], value, rtol=2e-4, atol=2e-6)
            for key in ("value", "surrogate", "entropy", "latent_alignment", "visual_kl", "state_kl"):
                assert rank["metrics"][key] == pytest.approx(expected[key], rel=1e-4, abs=2e-6)
