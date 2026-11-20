# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared decoder routing, gradient ownership and deployment exports."""

import pytest
import torch
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from isaaclab_tasks.contrib.nist.config.agents.shared_decoder_cfg import SharedDecoderActorCfg, SharedDecoderCriticCfg
from isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models import POLICY_BRANCH

pytestmark = pytest.mark.kitless


@pytest.fixture
def models():
    torch.manual_seed(17)
    obs = TensorDict(
        {
            "proprio": torch.randn(4, 10) + 2,
            "wrist_depth_1": torch.rand(4, 24, 32, 1),
            "wrist_depth_2": torch.rand(4, 24, 32, 1),
            "policy": torch.randn(4, 12),
            "perception": torch.randn(4, 18),
            POLICY_BRANCH: torch.tensor([[False], [True], [True], [False]]),
        },
        batch_size=[4],
    )
    groups = {
        "actor": ["proprio", "wrist_depth_1", "wrist_depth_2"],
        "state_actor": ["policy", "perception"],
        "critic": ["policy", "perception", "proprio"],
    }

    def build(cfg, obs_set, output_dim):
        kwargs = cfg.to_dict()
        cls = resolve_callable(kwargs.pop("class_name"))
        return cls(obs, groups, obs_set, output_dim, **kwargs)

    actor = build(SharedDecoderActorCfg(), "actor", 8)
    critic = build(SharedDecoderCriticCfg(), "critic", 1)
    return obs, actor, critic


def test_actor_and_critic_route_each_sample_to_its_generating_branch(models):
    obs, actor, critic = models
    branch = obs[POLICY_BRANCH]
    visual = obs.clone()
    visual[POLICY_BRANCH] = torch.zeros_like(branch)
    state = obs.clone()
    state[POLICY_BRANCH] = torch.ones_like(branch)
    for model in (actor, critic):
        visual_outputs, state_outputs = model(visual), model(state)
        assert not torch.allclose(visual_outputs, state_outputs)
        torch.testing.assert_close(model(obs), torch.where(branch, state_outputs, visual_outputs))
    assert critic(obs).shape == (4, 1)


@pytest.mark.parametrize("state_branch", [False, True])
def test_each_branch_updates_common_decoder_and_only_its_selected_encoder(models, state_branch):
    obs, actor, _ = models
    obs[POLICY_BRANCH].fill_(state_branch)
    actor(obs).square().sum().backward()

    def gradient_size(module):
        return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)

    assert gradient_size(actor.mlp) > 0
    selected, unselected = (
        (actor.state_encoder, actor.visual_encoder) if state_branch else (actor.visual_encoder, actor.state_encoder)
    )
    assert gradient_size(selected) > 0
    assert gradient_size(unselected) == 0
