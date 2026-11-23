# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared decoder routing, gradient ownership and deployment exports."""

import io

import numpy as np
import pytest
import torch
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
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
    assert isinstance(actor, SimBaModel)
    assert not hasattr(actor, "visual_encoder")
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
    visual_gradient = gradient_size(actor.encoders) + gradient_size(actor.visual_projection)
    state_gradient = gradient_size(actor.state_encoder)
    assert (state_gradient > 0) == state_branch
    assert (visual_gradient > 0) != state_branch


def test_visual_inference_and_script_need_no_privileged_observations(models):
    obs, actor, _ = models
    actor.update_normalization(obs)
    actor.eval()
    visual = obs.select("proprio", "wrist_depth_1", "wrist_depth_2")
    expected = actor(visual)
    changed_state = obs.clone()
    changed_state.pop(POLICY_BRANCH)
    changed_state["policy"].fill_(1000)
    changed_state["perception"].fill_(-1000)
    torch.testing.assert_close(actor(changed_state), expected)
    scripted = torch.jit.script(actor.as_jit())
    buffer = io.BytesIO()
    torch.jit.save(scripted, buffer)
    buffer.seek(0)
    reloaded = torch.jit.load(buffer)
    inputs = tuple(visual[name] for name in ("proprio", "wrist_depth_1", "wrist_depth_2"))
    torch.testing.assert_close(reloaded(*inputs), expected)
    assert not any("state_encoder" in name for name in reloaded.state_dict())


def test_onnx_export_matches_visual_actions_for_dynamic_batch(models, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    obs, actor, _ = models
    actor.update_normalization(obs)
    actor.eval()
    exported = actor.as_onnx()
    path = tmp_path / "visual.onnx"
    torch.onnx.export(
        exported,
        exported.get_dummy_inputs(),
        path,
        input_names=exported.input_names,
        output_names=exported.output_names,
        dynamic_axes={name: {0: "batch"} for name in (*exported.input_names, *exported.output_names)},
        opset_version=18,
        dynamo=False,
    )
    inputs = {name: obs[name].numpy() for name in exported.input_names}
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, inputs)[0]
    visual = obs.select(*exported.input_names)
    np.testing.assert_allclose(actual, actor(visual).detach().numpy(), rtol=1e-5, atol=1e-6)
