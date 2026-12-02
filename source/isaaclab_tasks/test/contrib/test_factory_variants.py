# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the homogeneous Factory assembly catalog."""

from __future__ import annotations

import copy
import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import warp as wp
from rsl_rl.algorithms import Distillation
from rsl_rl.modules import commit_normalization
from scipy.spatial.transform import Rotation
from tensordict import TensorDict

import isaaclab.utils.math as math_utils
from isaaclab import cloner
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationTermCfg, SceneEntityCfg

import isaaclab_tasks  # noqa: F401
import isaaclab_tasks.contrib.nist.mdp.observations as factory_observations
import isaaclab_tasks.contrib.nist.mdp.variant_events as factory_events
import isaaclab_tasks.contrib.nist.utils.collision_analyzer as factory_collision_analyzer
import isaaclab_tasks.contrib.nist.utils.rigid_object_hasher as factory_rigid_object_hasher
from isaaclab_tasks.contrib.nist.assembly_keypoints import SymmetryOffsets
from isaaclab_tasks.contrib.nist.assembly_profile import AssemblyProfile
from isaaclab_tasks.contrib.nist.assembly_variants import (
    ASSEMBLY_VARIANT_NAMES,
    ASSEMBLY_VARIANTS,
    DEFAULT_ASSEMBLY_VARIANT_NAMES,
    INDUSTREAL_ASSEMBLY_VARIANT_NAMES,
)
from isaaclab_tasks.contrib.nist.config.agents.mixed_rollout_distillation import MixedRolloutDistillation
from isaaclab_tasks.contrib.nist.config.agents.models import (
    DepthEncoder,
    DepthHistoryEncoder,
    MLPEncoder,
    SimBaBlock,
    SimBaModel,
    SimBaModelCfg,
    SimBaNetwork,
    SpatialSoftmax2d,
)
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_depth_distillation_cfg import (
    FactoryDepthDistillationRunnerCfg,
    FactoryDepthThirdPersonDistillationRunnerCfg,
)
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_depth_ppo_cfg import (
    FactoryDepthPPORunnerCfg,
    FactoryDepthThirdPersonPPORunnerCfg,
)
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import FactoryVariantPPORunnerCfg
from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_shared_decoder_cfg import FactorySharedDecoderPPORunnerCfg
from isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models import POLICY_BRANCH, STATE_LATENT_TARGET
from isaaclab_tasks.contrib.nist.config.agents.shared_decoder_ppo import SharedDecoderPPO
from isaaclab_tasks.contrib.nist.factory_depth_env_cfg import (
    FactoryDepthEnvCfg,
    FactoryDepthInsertionEnvCfg,
    FactoryDepthReachEnvCfg,
    FactoryDepthThirdPersonReachEnvCfg,
    FactoryDepthThirdPersonReachInsertionEnvCfg,
    FactoryDepthThreePhaseEnvCfg,
)
from isaaclab_tasks.contrib.nist.factory_env_cfg import FactoryBaseEnvCfg as StaticFactoryEnvCfg
from isaaclab_tasks.contrib.nist.factory_variant_env_cfg import (
    FactoryVariantEnvCfg,
    FactoryVariantObservationsCfg,
)
from isaaclab_tasks.contrib.nist.factory_variant_scene_cfg import FactoryVariantSceneCfg, _paired_clone_strategy
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import AssemblyVariantContext
from isaaclab_tasks.contrib.nist.mdp.depth import preprocess_factory_depth
from isaaclab_tasks.contrib.nist.mdp.observations import (
    _scene_point_cloud_in_root_frame,
    asset_link_velocity_in_root_asset_frame,
    scene_point_cloud_b,
    target_asset_pose_in_root_asset_frame,
)
from isaaclab_tasks.contrib.nist.utils import reset_state
from isaaclab_tasks.contrib.nist.utils.event_combinators import ChainedResetTerms
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset
from isaaclab_tasks.contrib.nist.utils.sampling import SamplerCfg, UniformSamplingStrategyCfg
from isaaclab_tasks.contrib.nist.utils.variant_event_combinators import (
    PreparedTermChoice,
    variant_reset_accumulator,
)
from isaaclab_tasks.contrib.nist.variant_reset_env_cfg import VARIANT_ACCUMULATOR_RESET
from isaaclab_tasks.core.lift.mdp.events_cfg import SuccessMonitorCfg


class _MeshAsset:
    def __init__(self, variant_ids: torch.Tensor):
        self.device = "cpu"
        self.num_instances = len(variant_ids)
        self.num_mesh_variants = len(ASSEMBLY_VARIANTS)
        ids = variant_ids.clone()
        self.mesh_variant_ids = SimpleNamespace(torch=ids, warp=wp.from_torch(ids))

    def write_mesh_variant_to_sim(self, variant_ids: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.mesh_variant_ids.torch[env_ids] = variant_ids


def _variant_context(
    variant_names: tuple[str, ...] = ASSEMBLY_VARIANT_NAMES,
    ids: torch.Tensor | None = None,
) -> tuple[AssemblyVariantContext, _MeshAsset, _MeshAsset]:
    ids = torch.arange(len(ASSEMBLY_VARIANTS), dtype=torch.int32) if ids is None else ids
    fixed, held = _MeshAsset(ids), _MeshAsset(ids)
    env = SimpleNamespace(
        device="cpu",
        num_envs=len(ids),
        scene={
            "fixed_asset": fixed,
            "held_asset": held,
            "nistboard": _MeshAsset(ids),
        },
    )
    cfg = EventTermCfg(
        func=AssemblyVariantContext,
        mode="startup",
        params={
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "variant_names": variant_names,
        },
    )
    return AssemblyVariantContext(cfg, env), fixed, held


def test_factory_variant_uses_the_nist_composition_root() -> None:
    """Register the variant task without preserving the former v2 API."""
    # Test discovery imports can mask package/submodule name collisions during a clean launch.
    subprocess.run([sys.executable, "-c", "import torch; import isaaclab_tasks"], check=True)
    spec = gym.spec("IsaacContrib-Factory-Variant-Franka")
    assert spec.kwargs["env_cfg_entry_point"] == (
        "isaaclab_tasks.contrib.nist.factory_variant_env_cfg:FactoryVariantEnvCfg"
    )
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith("rsl_rl_ppo_cfg:FactoryVariantPPORunnerCfg")
    assert not {
        "IsaacContrib-Factory-V2-Franka",
        "IsaacContrib-Factory-V2-Video-Franka",
    }.intersection(gym.registry)


def test_depth_student_keeps_teacher_observation_contract() -> None:
    """The PPO checkpoint loads against the original two teacher groups."""
    cfg = FactoryDepthDistillationRunnerCfg()
    ppo = FactoryVariantPPORunnerCfg()
    assert cfg.obs_groups["teacher"] == ppo.obs_groups.default["actor"]
    assert cfg.teacher.to_dict() == ppo.actor.to_dict()
    assert cfg.obs_groups["student"] == ["proprio", "wrist_depth_1", "wrist_depth_2"]
    env_cfg = FactoryDepthEnvCfg()
    assert env_cfg.observations.proprio.joint_pos.history_length == 5
    assert not hasattr(env_cfg.observations.proprio, "joint_vel")
    assert env_cfg.scene.wrist_camera_1.update_latest_camera_pose
    assert env_cfg.scene.wrist_camera_2.update_latest_camera_pose


def test_focused_insertion_uses_only_grasped_near_goal_starts() -> None:
    """Collect nontrivial near-goal starts without assembled reset states."""
    cfg = FactoryDepthInsertionEnvCfg()
    choice = cfg.events.reset_strategies.params["reset_term"].params["terms"]["reset_strategies"].params
    assert list(choice["terms"]) == ["grasped_near_goal"]
    wrist = gym.spec("IsaacContrib-Factory-Variant-Depth-Insertion-Franka")
    external = gym.spec("IsaacContrib-Factory-Variant-Depth-ThirdPerson-Insertion-Franka")
    assert "rsl_rl_distillation_cfg_entry_point" in wrist.kwargs
    assert wrist.kwargs["rsl_rl_cfg_entry_point"].endswith("rsl_rl_depth_ppo_cfg:FactoryDepthPPORunnerCfg")
    assert "rsl_rl_distillation_cfg_entry_point" in external.kwargs


def test_depth_three_phase_reset_mix_and_ppo_registration() -> None:
    """The broader focused task selects exactly the requested reset phases."""
    cfg = FactoryDepthThreePhaseEnvCfg()
    choice = cfg.events.reset_strategies.params["reset_term"].params["terms"]["reset_strategies"].params
    assert list(choice["terms"]) == ["grasped_near_goal", "start_near_assembled", "start_assembled"]
    spec = gym.spec("IsaacContrib-Factory-Variant-Depth-ThreePhase-Franka")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith("rsl_rl_depth_ppo_cfg:FactoryDepthPPORunnerCfg")


def test_depth_reach_tasks_balance_pick_and_random_starts() -> None:
    """The reach distillation tasks sample both reset modes and four target variants uniformly."""
    expected_variants = ("rod_insert_12mm", "rod_insert_16mm", "peg_insert_12mm", "peg_insert_16mm")
    for cfg_type in (FactoryDepthReachEnvCfg, FactoryDepthThirdPersonReachEnvCfg):
        cfg = cfg_type()
        reset = cfg.events.reset_strategies.params
        choice = reset["reset_term"].params["terms"]["reset_strategies"].params
        assert tuple(cfg.events.assembly_variants.params["variant_names"]) == expected_variants
        assert list(choice["terms"]) == ["start_pick", "start_random"]
        assert isinstance(reset["sampling"].strategies[0], UniformSamplingStrategyCfg)
        assert reset["sampling"].eps == 0.0

    wrist = gym.spec("IsaacContrib-Factory-Variant-Depth-Reach-Franka")
    external = gym.spec("IsaacContrib-Factory-Variant-Depth-ThirdPerson-Reach-Franka")
    assert "rsl_rl_distillation_cfg_entry_point" in wrist.kwargs
    assert "rsl_rl_distillation_cfg_entry_point" in external.kwargs


def test_third_person_reach_insertion_combines_reach_and_precision_resets() -> None:
    """The combined student task balances reach and grasped near-goal resets."""
    cfg = FactoryDepthThirdPersonReachInsertionEnvCfg()
    reset = cfg.events.reset_strategies.params
    choice = reset["reset_term"].params["terms"]["reset_strategies"].params
    assert list(choice["terms"]) == ["start_pick", "start_random", "grasped_near_goal"]
    assert tuple(cfg.events.assembly_variants.params["variant_names"]) == (
        "rod_insert_12mm",
        "rod_insert_16mm",
        "peg_insert_12mm",
        "peg_insert_16mm",
    )
    assert isinstance(reset["sampling"].strategies[0], UniformSamplingStrategyCfg)
    assert reset["sampling"].eps == 0.0
    task = gym.spec("IsaacContrib-Factory-Variant-Depth-ThirdPerson-Reach-Insertion-Franka")
    assert "rsl_rl_distillation_cfg_entry_point" in task.kwargs


def test_mixed_distillation_keeps_rollout_source_until_episode_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A completed environment can switch source while an ongoing one keeps its source."""
    student_actions = torch.tensor([[1.0], [2.0]])
    teacher_actions = torch.tensor([[3.0], [4.0]])
    monkeypatch.setattr(Distillation, "act", lambda self, obs: student_actions)
    monkeypatch.setattr(Distillation, "process_env_step", lambda self, *args: None)
    algorithm = object.__new__(MixedRolloutDistillation)
    algorithm.transition = SimpleNamespace(privileged_actions=teacher_actions, actions=None)
    algorithm.teacher_rollout_prob = 0.0
    algorithm._teacher_episode_mask = torch.tensor([True, True])
    extras = {}
    algorithm.process_env_step(None, None, torch.tensor([[1], [0]]), extras)
    torch.testing.assert_close(algorithm.act(None), torch.tensor([[1.0], [4.0]]))
    torch.testing.assert_close(algorithm.transition.privileged_actions, teacher_actions)
    assert extras["log"]["Mix/teacher_rollout_fraction"] == 1.0


def test_factory_depth_ppo_uses_images_only_for_actor() -> None:
    """Direct PPO trains the depth actor while keeping privileged inputs in the critic."""
    spec = gym.spec("IsaacContrib-Factory-Variant-Depth-Franka")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith("rsl_rl_depth_ppo_cfg:FactoryDepthPPORunnerCfg")

    cfg = FactoryDepthPPORunnerCfg()
    assert cfg.class_name == "OnPolicyRunner"
    assert cfg.obs_groups == {
        "actor": ["proprio", "wrist_depth_1", "wrist_depth_2"],
        "critic": ["policy", "perception"],
    }
    assert set(cfg.actor.encoder_cfg) == {"wrist_depth_1", "wrist_depth_2"}
    assert set(cfg.critic.encoder_cfg) == {"perception"}
    assert cfg.actor.distribution_cfg.init_std == FactoryVariantPPORunnerCfg().actor.distribution_cfg.init_std

    external_spec = gym.spec("IsaacContrib-Factory-Variant-Depth-ThirdPerson-Franka")
    assert external_spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
        "rsl_rl_depth_ppo_cfg:FactoryDepthThirdPersonPPORunnerCfg"
    )
    external_cfg = FactoryDepthThirdPersonPPORunnerCfg()
    assert external_cfg.obs_groups["actor"] == ["proprio", "wrist_depth_1", "wrist_depth_2", "third_person_depth"]
    assert external_cfg.obs_groups["critic"] == cfg.obs_groups["critic"]
    assert set(external_cfg.actor.encoder_cfg) == {"wrist_depth_1", "wrist_depth_2", "third_person_depth"}
    assert external_cfg.actor.distribution_cfg.init_std == cfg.actor.distribution_cfg.init_std


def _shared_decoder_algorithm(
    alignment_coef: float = 0.1,
    separate_decoder: bool = False,
    alignment_decay: bool = True,
    decision_aware: bool = False,
    beta: bool = False,
) -> tuple[SharedDecoderPPO, TensorDict]:
    torch.manual_seed(42)
    obs = TensorDict(
        {
            "proprio": torch.randn(4, 4),
            "policy": torch.randn(4, 5),
            "perception": torch.randn(4, 6),
            "wrist_depth_1": torch.rand(4, 16, 16, 2),
            "wrist_depth_2": torch.rand(4, 16, 16, 2),
        },
        batch_size=[4],
    )
    cfg = FactorySharedDecoderPPORunnerCfg()
    if decision_aware:
        from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_shared_decoder_cfg import (
            FactoryDecisionBetaDistributionCfg,
            FactoryDecisionDistributionCfg,
        )

        cfg.actor.class_name = "isaaclab_tasks.contrib.nist.config.agents.decision_policy:FactoryDecisionActor"
        cfg.actor.distribution_cfg = FactoryDecisionBetaDistributionCfg() if beta else FactoryDecisionDistributionCfg()
        obs["proprio"][:, -2:] = torch.tensor([[1.0, 0.0], [1.0, 0.5], [0.0, 0.0], [0.0, 0.5]])
    cfg.actor.latent_dim = 8
    cfg.actor.hidden_dim = 16
    cfg.actor.num_blocks = 1
    if separate_decoder:
        cfg.actor.class_name = "isaaclab_tasks.contrib.nist.config.agents.shared_decoder_models:SeparateDecoderActor"
    for model in (cfg.actor.visual_model_cfg, cfg.actor.state_model_cfg, cfg.critic):
        model.hidden_dim = 16
        model.num_blocks = 1
    cfg.actor.state_model_cfg.encoder_cfg = {
        "perception": SimBaModelCfg.MLPEncoderCfg(hidden_dims=[8], output_dim=8, activation="elu")
    }
    cfg.critic.encoder_cfg = cfg.actor.state_model_cfg.encoder_cfg.copy()
    cfg.num_steps_per_env = 2
    cfg.algorithm.num_learning_epochs = 1
    cfg.algorithm.num_mini_batches = 2
    cfg.algorithm.alignment_coef = alignment_coef
    cfg.algorithm.alignment_decay = alignment_decay
    cfg.algorithm.schedule_start = 1
    cfg.algorithm.schedule_end = 3
    config = cfg.to_dict()
    config["multi_gpu"] = None
    algorithm = SharedDecoderPPO.construct_algorithm(
        obs,
        SimpleNamespace(
            num_envs=4,
            num_actions=8 if decision_aware else 2,
            unwrapped=SimpleNamespace(
                event_manager=SimpleNamespace(
                    get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace(policy_branch=None))
                )
            ),
        ),
        config,
        "cpu",
    )
    algorithm._state_episode_mask = torch.tensor([False, False, True, True])
    return algorithm, obs


def test_factory_shared_decoder_routes_actions_and_preserves_behavior_likelihoods() -> None:
    """Shuffled PPO batches retain the generating path and frozen rollout targets."""
    algorithm, obs = _shared_decoder_algorithm()
    with torch.no_grad():
        visual_actions = algorithm.actor(obs)
        state_obs = obs.copy()
        state_obs[POLICY_BRANCH] = torch.ones(4, 1)
        state_actions = algorithm.actor(state_obs)
        mixed_actions = algorithm.actor(algorithm._with_branch(obs))
    torch.testing.assert_close(
        mixed_actions,
        torch.where(algorithm._state_episode_mask.unsqueeze(-1), state_actions, visual_actions),
    )
    for _ in range(2):
        with torch.no_grad():
            algorithm.act(obs)
            expected_target = algorithm.actor.state_latent.clone()
            algorithm.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
        torch.testing.assert_close(
            algorithm.storage.observations[STATE_LATENT_TARGET][algorithm.storage.step - 1], expected_target
        )
    batch = next(algorithm.storage.mini_batch_generator(1, 1))
    algorithm.actor(batch.observations, stochastic_output=True)
    ratio = (algorithm.actor.get_output_log_prob(batch.actions) - batch.old_actions_log_prob.squeeze(-1)).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    assert not batch.observations[STATE_LATENT_TARGET].requires_grad
    torch.testing.assert_close(
        algorithm.storage.observations[POLICY_BRANCH][0, :, 0].bool(), torch.tensor([False, False, True, True])
    )
    algorithm.state_rollout_prob_initial = 1.0
    with torch.no_grad():
        algorithm.act(obs)
        # Reuse a fresh storage cursor to check episode assignment at the boundary.
        algorithm.storage.clear()
        algorithm.process_env_step(obs, torch.ones(4), torch.tensor([0, 1, 0, 0]), {})
    torch.testing.assert_close(algorithm._state_episode_mask, torch.tensor([False, True, True, True]))


def test_factory_shared_decoder_alignment_updates_only_visual_encoder() -> None:
    """One-way alignment leaves the state encoder and action decoder without gradients."""
    algorithm, obs = _shared_decoder_algorithm()
    algorithm.actor(algorithm._with_branch(obs))
    target = algorithm.actor.state_latent.detach().clone()
    loss = (algorithm.actor.visual_latent - target).square().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in algorithm.actor.visual_encoder.parameters())
    assert all(p.grad is None for p in algorithm.actor.state_encoder.parameters())
    assert all(p.grad is None for p in algorithm.actor.mlp.parameters())


@pytest.mark.parametrize("separate_decoder", [False, True])
def test_factory_shared_decoder_visual_export_needs_no_privileged_observations(separate_decoder: bool) -> None:
    """Deployment and scripted inference consume only proprioception and cameras."""
    algorithm, obs = _shared_decoder_algorithm(separate_decoder=separate_decoder)
    actor = algorithm.actor.eval()
    visual_obs = obs.select("proprio", "wrist_depth_1", "wrist_depth_2")
    expected = actor(visual_obs)
    altered = obs.clone()
    altered["policy"].fill_(100)
    altered["perception"].fill_(-100)
    torch.testing.assert_close(actor(altered), expected)
    exported = torch.jit.script(actor.as_jit())
    torch.testing.assert_close(exported(*visual_obs.values()), expected)
    onnx = actor.as_onnx()
    assert onnx.input_names == ["obs", "wrist_depth_1", "wrist_depth_2"]
    assert len(onnx.get_dummy_inputs()) == 3
    assert not any("state_encoder" in key for key in exported.state_dict())
    assert not any("state_decoder" in key for key in exported.state_dict())


@pytest.mark.parametrize(
    "alignment_coef,separate_decoder,alignment_decay",
    [(0.0, False, True), (0.1, False, True), (0.1, True, True), (0.1, False, False)],
)
def test_factory_shared_decoder_ppo_update_and_schedule_resume(
    alignment_coef: float, separate_decoder: bool, alignment_decay: bool
) -> None:
    """Both policies and the common decoder learn; resumed schedules retain their phase."""
    algorithm, obs = _shared_decoder_algorithm(alignment_coef, separate_decoder, alignment_decay)
    modules = (algorithm.actor.visual_encoder, algorithm.actor.state_encoder, algorithm.actor.mlp)
    if separate_decoder:
        modules += (algorithm.actor.state_decoder,)
    before = [[p.detach().clone() for p in module.parameters()] for module in modules]
    for _ in range(2):
        with torch.no_grad():
            algorithm.act(obs)
            algorithm.process_env_step(obs, torch.tensor([1.0, 3.0, 2.0, 5.0]), torch.zeros(4), {})
    with torch.no_grad():
        algorithm.compute_returns(obs)
    metrics = algorithm.update()
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["alignment_weight"] == alignment_coef
    assert metrics["state_rollout_fraction"] == 0.5
    for module, previous in zip(modules, before, strict=True):
        assert any(not torch.equal(p, old) for p, old in zip(module.parameters(), previous, strict=True))
    checkpoint = algorithm.save()
    restored, _ = _shared_decoder_algorithm(alignment_coef, separate_decoder, alignment_decay)
    assert restored.load(checkpoint)
    assert restored.schedule_updates == algorithm.schedule_updates == 1
    restored.schedule_updates = restored.schedule_end
    assert restored.state_rollout_prob == 0
    restored._state_episode_mask.zero_()
    for _ in range(2):
        with torch.no_grad():
            restored.act(obs)
            restored.process_env_step(obs, torch.ones(4), torch.ones(4), {})
    with torch.no_grad():
        restored.compute_returns(obs)
    final_metrics = restored.update()
    assert final_metrics["alignment_weight"] == (0 if alignment_decay else alignment_coef)
    assert final_metrics["state_loss_weight"] == 0
    assert all(np.isfinite(value) for value in final_metrics.values())


def test_factory_shared_decoder_timeout_uses_terminal_value_of_generating_path() -> None:
    """Timeout bootstrap uses pre-reset observations and the old episode's value head."""
    algorithm, obs = _shared_decoder_algorithm()
    terminal = obs.clone()
    terminal["policy"] += 3
    with torch.no_grad():
        algorithm.act(obs)
        old_values = algorithm.transition.values.clone()
        final_values = algorithm.critic(algorithm._with_branch(terminal)).squeeze(-1)
        algorithm.process_env_step(
            obs,
            torch.ones(4),
            torch.ones(4),
            {"time_outs": torch.tensor([True, False, True, False]), "final_obs": terminal},
        )
    expected = torch.ones(4) + algorithm.gamma * final_values * torch.tensor([1, 0, 1, 0])
    torch.testing.assert_close(algorithm.storage.rewards[0, :, 0], expected)
    torch.testing.assert_close(algorithm.storage.values[0], old_values)


def test_factory_shared_decoder_values_and_advantages_are_policy_specific() -> None:
    """The value head and advantage moments follow the episode's policy identity."""
    algorithm, obs = _shared_decoder_algorithm()
    with torch.no_grad():
        # A known constant return for each policy makes the routing contract explicit.
        algorithm.critic.mlp[-1].weight.zero_()
        algorithm.critic.mlp[-1].bias.copy_(torch.tensor([2.0, 8.0]))
        values = algorithm.critic(algorithm._with_branch(obs))
    torch.testing.assert_close(values[:, 0], torch.tensor([2.0, 2.0, 8.0, 8.0]))
    advantages = torch.tensor([[1.0], [3.0], [100.0], [104.0]])
    branch = algorithm._state_episode_mask.unsqueeze(-1)
    actual = algorithm._normalize_advantages(advantages, branch)
    expected = torch.cat([(group - group.mean()) / group.std() for group in advantages.split(2)])
    torch.testing.assert_close(actual, expected)


def test_factory_separate_decoder_ablation_keeps_policy_gradients_independent() -> None:
    """State PPO cannot update visual decoder weights in the sharing ablation."""
    algorithm, obs = _shared_decoder_algorithm(separate_decoder=True)
    actor = algorithm.actor
    visual_actions = actor(obs).detach()
    for state_branch in (True, False):
        actor.zero_grad(set_to_none=True)
        algorithm._state_episode_mask.fill_(state_branch)
        actor(algorithm._with_branch(obs)).square().mean().backward()
        active = actor.state_decoder if state_branch else actor.mlp
        inactive = actor.mlp if state_branch else actor.state_decoder
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in active.parameters())
        assert all(p.grad is None or p.grad.abs().sum() == 0 for p in inactive.parameters())
    with torch.no_grad():
        for parameter in actor.state_decoder.parameters():
            parameter.add_(0.1)
    torch.testing.assert_close(actor(obs), visual_actions)


def test_factory_depth_preprocessing_and_encoder() -> None:
    """Invalid depth remains distinguishable from valid near-range depth."""
    depth = torch.tensor([[[[1.0], [float("inf")]], [[0.01], [2.0]]]])
    image = preprocess_factory_depth(depth, output_size=None)
    expected = torch.tensor([[[[0.5, 1.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]]]])
    torch.testing.assert_close(image, expected)
    encoder = DepthEncoder((2, 2, 2), output_dim=8)
    assert encoder(image).shape == (1, 8)


@pytest.mark.parametrize("pooling", ["avg", "spatial_softmax"])
@pytest.mark.parametrize("checkpoint_frames", [False, True])
def test_factory_depth_history_preserves_order_and_frame_gradients(pooling: str, checkpoint_frames: bool) -> None:
    """All frames use the same encoder while temporal order remains observable."""
    torch.manual_seed(42)
    encoder = DepthHistoryEncoder((3, 16, 16, 2), output_dim=8, pooling=pooling, checkpoint_frames=checkpoint_frames)
    frames = torch.rand(2, 3, 16, 16, 2, requires_grad=True)
    actual = encoder(frames)
    # A batched call to the single-frame encoder is an independent reference for sharing.
    expected = encoder.fusion(encoder.frame_encoder(frames.flatten(0, 1)).reshape(2, -1))
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, encoder(frames.flip(1)))
    inputs = (frames, *encoder.parameters())
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
        assert torch.isfinite(actual_grad).all()
    assert (actual_grads[0].abs().sum(dim=(0, 2, 3, 4)) > 0).all()
    assert actual_grads[1].abs().sum() > 0


def test_factory_depth_spatial_softmax_preserves_feature_locations() -> None:
    """Spatial softmax returns channel-wise coordinates and supports a depth encoder."""
    features = torch.full((1, 2, 3, 5), -50.0)
    features[0, 0, 0, 3] = 50.0
    features[0, 1, 2, 1] = 50.0
    keypoints = SpatialSoftmax2d(2, 3, 5)(features)
    torch.testing.assert_close(keypoints, torch.tensor([[0.5, -0.5, -1.0, 1.0]]))
    encoder = DepthEncoder((16, 16, 2), output_dim=8, pooling="spatial_softmax")
    assert encoder(torch.zeros(2, 16, 16, 2)).shape == (2, 8)


def test_factory_depth_spatial_softmax_loads_across_image_resolutions() -> None:
    """Spatial-softmax checkpoints remain loadable when the image size changes."""
    low_resolution = DepthEncoder((128, 128, 2), output_dim=8, pooling="spatial_softmax")
    high_resolution = DepthEncoder((256, 256, 2), output_dim=8, pooling="spatial_softmax")
    legacy_state = low_resolution.state_dict()
    legacy_state["cnn.6.pos_x"] = low_resolution.cnn[6].pos_x.clone()
    legacy_state["cnn.6.pos_y"] = low_resolution.cnn[6].pos_y.clone()
    high_resolution.load_state_dict(legacy_state)
    assert high_resolution(torch.zeros(2, 256, 256, 2)).shape == (2, 8)


@pytest.mark.parametrize("pooling", ["avg", "spatial_softmax"])
@pytest.mark.parametrize("history_length", [0, 3])
@pytest.mark.parametrize(
    "runner_cfg", [FactoryDepthDistillationRunnerCfg, FactoryDepthThirdPersonDistillationRunnerCfg]
)
def test_factory_depth_student_exports_all_cameras(runner_cfg: type, pooling: str, history_length: int) -> None:
    """Exported student inference preserves both wrist inputs and the optional external input."""
    cfg = runner_cfg()
    for group, encoder_cfg in cfg.student.encoder_cfg.items():
        if history_length:
            cfg.student.encoder_cfg[group] = SimBaModelCfg.DepthHistoryEncoderCfg(
                pooling=pooling, checkpoint_frames=True
            )
        else:
            encoder_cfg.pooling = pooling
    groups = cfg.obs_groups["student"]
    image_shape = (history_length, 16, 16, 2) if history_length else (16, 16, 2)
    obs = TensorDict(
        {group: torch.zeros(2, 85) if group == "proprio" else torch.zeros(2, *image_shape) for group in groups},
        batch_size=[2],
    )
    model_cfg = cfg.student.to_dict()
    model_cfg.pop("class_name")
    model = SimBaModel(obs, cfg.obs_groups, "student", 8, **model_cfg)
    inputs = (obs["proprio"], *(obs[group] for group in groups[1:]))
    scripted = torch.jit.script(model.as_jit())
    torch.testing.assert_close(scripted(*inputs), model(obs))
    onnx_model = model.as_onnx()
    assert onnx_model.input_names == ["obs", *groups[1:]]
    assert len(onnx_model.get_dummy_inputs()) == len(groups)


def test_scene_uses_one_ordered_pair_bank() -> None:
    """Keep NIST indices stable and pair both mesh banks across the full catalog."""
    scene = FactoryVariantSceneCfg()
    assert len(DEFAULT_ASSEMBLY_VARIANT_NAMES) == 19
    assert "nut_thread_m4" not in DEFAULT_ASSEMBLY_VARIANT_NAMES
    assert len(INDUSTREAL_ASSEMBLY_VARIANT_NAMES) == 11
    assert ASSEMBLY_VARIANT_NAMES == DEFAULT_ASSEMBLY_VARIANT_NAMES
    assert len(set(ASSEMBLY_VARIANT_NAMES)) == len(ASSEMBLY_VARIANTS)
    assert set(ASSEMBLY_VARIANT_NAMES).issuperset({"gear_mesh_small", "gear_mesh_medium", "gear_mesh_large"})
    assert scene.fixed_asset.mesh_variants_enabled
    assert scene.held_asset.mesh_variants_enabled
    assert scene.held_asset.mesh_variant_inertia_diagonal_offset == 1.0e-5

    fixed_paths = [cfg.usd_path for cfg in scene.fixed_asset.spawn.assets_cfg]
    held_paths = [cfg.usd_path for cfg in scene.held_asset.spawn.assets_cfg]
    assert fixed_paths == [variant.fixed_asset.spawn.usd_path for variant in ASSEMBLY_VARIANTS]
    assert held_paths == [variant.held_asset.spawn.usd_path for variant in ASSEMBLY_VARIANTS]


def test_industreal_variants_are_opt_in_with_deeper_socket_geometry() -> None:
    """Default sampling stays NIST-only while explicit selections use the new geometry."""
    cfg = FactoryVariantEnvCfg()
    assert cfg.events.assembly_variants.params["variant_names"] == DEFAULT_ASSEMBLY_VARIANT_NAMES
    for variant in ASSEMBLY_VARIANTS[20:28]:
        assert variant.fixed_tip.pos[2] == 0.028
        assert variant.held_align.pos[2] == 0.003
        assert variant.profile.segments[0].distance[2] == 0.025
        stem = variant.fixed_asset.prim_path.rsplit("/", 1)[-1].lower()
        assert variant.fixed_asset.spawn.usd_path.endswith(f"{stem}.usd")
    for variant in ASSEMBLY_VARIANTS[28:]:
        assert variant.fixed_asset.spawn.usd_path.endswith("industreal_gear_base.usd")
        assert variant.profile.segments[0].distance[2] == 0.020

    industreal, _, _ = _variant_context(INDUSTREAL_ASSEMBLY_VARIANT_NAMES)
    torch.testing.assert_close(industreal.mesh_variant_ids, torch.arange(20, 31))
    mixed, _, _ = _variant_context(("rod_insert_4mm", "industreal_rod_insert_4mm"))
    torch.testing.assert_close(mixed.mesh_variant_ids, torch.tensor([7, 20]))
    industreal_group, _, _ = _variant_context(("industreal",))
    torch.testing.assert_close(industreal_group.mesh_variant_ids, torch.arange(20, 31))
    mixed_group, _, _ = _variant_context(("rod_insert_4mm", "industreal"))
    torch.testing.assert_close(mixed_group.mesh_variant_ids, torch.tensor([7, *range(20, 31)]))


def test_variant_configuration_has_one_owner() -> None:
    """Forbid restoring a package whose only purpose is selecting a config."""
    contrib_root = Path(__file__).parents[2] / "isaaclab_tasks" / "contrib"
    assert not (contrib_root / "nistv2").exists()
    assert [path.relative_to(contrib_root).as_posix() for path in contrib_root.rglob("factory_variant_env_cfg.py")] == [
        "nist/factory_variant_env_cfg.py"
    ]


def test_static_and_variant_event_compositions_remain_distinct() -> None:
    """Preserve static inertia setup and initialize variants before dependent terms."""
    static = StaticFactoryEnvCfg()
    variant = FactoryVariantEnvCfg()

    assert tuple(static.events.to_dict()) == (
        "held_asset_material",
        "held_asset_inertia",
        "fixed_asset_material",
        "robot_material",
        "reset_strategies",
    )
    assert tuple(variant.events.to_dict()) == (
        "assembly_variants",
        "held_asset_material",
        "fixed_asset_material",
        "robot_material",
        "reset_strategies",
    )
    assert static.sim.render_interval == 1
    assert variant.sim.render_interval == variant.decimation


def test_clone_strategy_only_emits_matching_pair_indices() -> None:
    """Never seed Newton with a crossed fixed/held pair."""
    indices = torch.arange(len(ASSEMBLY_VARIANTS))
    paired = indices[:, None].expand(-1, 2)
    crossed = paired.clone()
    crossed[:, 1] = crossed[:, 1].roll(1)
    combinations = torch.cat((paired, crossed))
    chosen = _paired_clone_strategy(combinations, 4, "cpu")

    torch.testing.assert_close(chosen, chosen[:, :1].expand_as(chosen))
    torch.testing.assert_close(chosen[:, 0], indices[:4])


def test_four_world_plan_stages_complete_variant_bank() -> None:
    """Keep every variant source available without adding live worlds."""
    scene = FactoryVariantSceneCfg(num_envs=4)
    for asset in (scene.fixed_asset, scene.held_asset):
        asset.prim_path = cloner.expand_env_regex_ns(asset.prim_path, scene.clone_cfg.clone_template)
    plan = cloner.make_clone_plan(
        [scene.fixed_asset, scene.held_asset],
        num_clones=4,
        env_spacing=scene.env_spacing,
        device="cpu",
        clone_strategy=_paired_clone_strategy,
        env_template=scene.clone_cfg.clone_template,
    )

    assert plan.clone_mask.shape == (2 * len(ASSEMBLY_VARIANTS), 4)
    for paths in (scene.fixed_asset.spawn.spawn_paths, scene.held_asset.spawn.spawn_paths):
        assert paths is not None
        assert len(paths) == len(ASSEMBLY_VARIANTS)
        assert all(path is not None for path in paths)
        assert sum(path.startswith("/World/envs/") for path in paths) == 4


def test_context_gathers_all_variant_geometry_from_mesh_ids() -> None:
    """Use the Newton mesh index as the sole task-geometry index."""
    context, fixed, held = _variant_context()
    env_ids = torch.arange(len(ASSEMBLY_VARIANTS))
    zeros = torch.zeros((len(env_ids), 3))
    identity = math_utils.default_orientation(len(env_ids), "cpu")

    offsets = {
        "board": [variant.board_offset for variant in ASSEMBLY_VARIANTS],
        "fixed_tip": [variant.fixed_tip for variant in ASSEMBLY_VARIANTS],
        "held_align": [variant.held_align for variant in ASSEMBLY_VARIANTS],
        "held_grasp_point": [variant.held_grasp_point for variant in ASSEMBLY_VARIANTS],
        "held_grasp_middle": [variant.held_grasp_middle for variant in ASSEMBLY_VARIANTS],
        "assembled": [AssemblyProfile(variant.profile).assembled_offset for variant in ASSEMBLY_VARIANTS],
    }
    for name, expected in offsets.items():
        pos, quat = context.combine(name, zeros, identity, env_ids)
        torch.testing.assert_close(pos, torch.tensor([offset.pos for offset in expected]))
        torch.testing.assert_close(quat, torch.tensor([offset.quat for offset in expected]))

    torch.testing.assert_close(
        context.grasp_diameter(env_ids),
        torch.tensor([variant.held_grasp_diameter for variant in ASSEMBLY_VARIANTS]),
    )
    axes = ("x", "y", "z", "roll", "pitch", "yaw")
    expected_ranges = torch.tensor(
        [[variant.grasped_pose_range[axis] for axis in axes] for variant in ASSEMBLY_VARIANTS]
    )
    torch.testing.assert_close(context.pose_range("grasped", env_ids), expected_ranges)
    static_offset = wp.to_torch(context.offset_warp(Offset(pos=(0.25, 0.0, 0.0))))
    torch.testing.assert_close(static_offset[:, 0], torch.full((len(ASSEMBLY_VARIANTS),), 0.25))
    torch.manual_seed(7)
    profile_pos, profile_quat = context.sample_profile((0.0, 0.0), env_ids)
    torch.manual_seed(7)
    expected_profile = [AssemblyProfile(variant.profile).sample((0.0, 0.0), 1, "cpu") for variant in ASSEMBLY_VARIANTS]
    torch.testing.assert_close(profile_pos, torch.cat([sample[0] for sample in expected_profile]))
    torch.testing.assert_close(profile_quat, torch.cat([sample[1] for sample in expected_profile]))
    torch.testing.assert_close(context.one_hot(), torch.eye(len(ASSEMBLY_VARIANTS)))

    prepared = env_ids.flip(0)
    context.prepare(prepared)
    context.select(env_ids)
    torch.testing.assert_close(fixed.mesh_variant_ids.torch, prepared.to(torch.int32))
    torch.testing.assert_close(held.mesh_variant_ids.torch, prepared.to(torch.int32))
    torch.testing.assert_close(context.board.mesh_variant_ids.torch, prepared.to(torch.int32))


def test_context_defaults_selection_to_first_variant() -> None:
    """Keep startup selection valid before the accumulator prepares a batch."""
    context, fixed, held = _variant_context()
    env_ids = torch.arange(len(ASSEMBLY_VARIANTS))

    context.select(env_ids)

    expected = torch.zeros(len(env_ids), dtype=torch.int32)
    torch.testing.assert_close(fixed.mesh_variant_ids.torch, expected)
    torch.testing.assert_close(held.mesh_variant_ids.torch, expected)


def test_reset_partition_defaults_to_first_choice() -> None:
    """Keep the dispatcher valid before the accumulator prepares a batch."""
    selected = torch.full((4,), -1, dtype=torch.long)

    def select_first(_env, env_ids):
        selected[env_ids] = 0

    def select_second(_env, env_ids):
        selected[env_ids] = 1

    terms = {
        "first": EventTermCfg(func=select_first, mode="reset"),
        "second": EventTermCfg(func=select_second, mode="reset"),
    }
    cfg = EventTermCfg(func=PreparedTermChoice, mode="reset", params={"terms": terms})
    env = SimpleNamespace(num_envs=4, device="cpu")
    choice = PreparedTermChoice(cfg, env)
    env_ids = torch.arange(4)

    choice(env, env_ids, terms)
    torch.testing.assert_close(selected, torch.zeros(4, dtype=torch.long))

    choice.prepare(torch.ones(4, dtype=torch.long))
    choice(env, env_ids, terms)
    torch.testing.assert_close(selected, torch.ones(4, dtype=torch.long))


def test_pose_observation_caches_inputs_and_tracks_live_variant_ids() -> None:
    """Resolve invariant inputs once while following mesh changes."""
    target_pose = torch.tensor(
        [
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        ]
    )
    root_pose = torch.tensor(
        [
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        ]
    )
    scene_reads: list[str] = []

    class Scene(dict):
        def __getitem__(self, name: str):
            scene_reads.append(name)
            return super().__getitem__(name)

    variant_reads: list[str] = []
    variant_ids = torch.tensor([0, 1], dtype=torch.int32)
    variant_offsets = wp.array(
        [
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=wp.transformf,
        device="cpu",
    )

    def offset_warp(offset: Offset | str) -> wp.array(dtype=wp.transformf):
        if isinstance(offset, str):
            return variant_offsets
        return wp.full(2, wp.transformf(*offset.pose), dtype=wp.transformf, device="cpu")

    variants = SimpleNamespace(variant_ids_warp=wp.from_torch(variant_ids), offset_warp=offset_warp)
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        scene=Scene(
            target=SimpleNamespace(
                data=SimpleNamespace(
                    body_link_pose_w=SimpleNamespace(
                        warp=wp.array(target_pose.numpy(), dtype=wp.transformf, device="cpu")
                    )
                )
            ),
            root=SimpleNamespace(
                data=SimpleNamespace(
                    body_link_pose_w=SimpleNamespace(
                        warp=wp.array(root_pose.numpy(), dtype=wp.transformf, device="cpu")
                    )
                )
            ),
        ),
        event_manager=SimpleNamespace(
            get_term_cfg=lambda name: variant_reads.append(name) or SimpleNamespace(func=variants)
        ),
    )
    cfg = ObservationTermCfg(
        func=target_asset_pose_in_root_asset_frame,
        params={
            "target_asset_cfg": SceneEntityCfg("target", body_ids=[1]),
            "root_asset_cfg": SceneEntityCfg("root", body_ids=[0]),
            "target_asset_offset": "target_frame",
            "root_asset_offset": Offset(pos=(0.25, 0.0, 0.0)),
        },
    )

    term = target_asset_pose_in_root_asset_frame(cfg, env)
    assert isinstance(term, ManagerTermBase)
    expected = torch.tensor([[1.25, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    torch.testing.assert_close(term(env, **cfg.params), expected)

    variant_ids.copy_(torch.tensor([1, 0], dtype=torch.int32))
    expected = torch.tensor([[1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.75, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    torch.testing.assert_close(term(env, **cfg.params), expected)

    assert scene_reads == ["target", "root"]
    assert variant_reads == ["assembly_variants"]


def test_pose_observation_uses_one_offset_parameter_per_frame() -> None:
    """Keep static and variant offsets in the same parameters."""
    parameters = inspect.signature(target_asset_pose_in_root_asset_frame.__call__).parameters
    assert "target_asset_offset" in parameters
    assert "root_asset_offset" in parameters
    assert isinstance(parameters["target_asset_offset"].default, Offset)
    assert isinstance(parameters["root_asset_offset"].default, Offset)
    assert "variant_context" not in parameters
    assert "target_variant_offset" not in parameters
    assert "root_variant_offset" not in parameters


def test_pose_observation_supports_v1_static_offsets_without_variant_context() -> None:
    """Keep the canonical observation usable by the static V1 composition."""
    target_pose = wp.array([[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], dtype=wp.transformf, device="cpu")
    root_pose = wp.array([[[0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], dtype=wp.transformf, device="cpu")
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        scene={
            "target": SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(warp=target_pose))),
            "root": SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(warp=root_pose))),
        },
    )
    cfg = ObservationTermCfg(
        func=target_asset_pose_in_root_asset_frame,
        params={
            "target_asset_cfg": SceneEntityCfg("target"),
            "root_asset_cfg": SceneEntityCfg("root"),
            "target_asset_offset": Offset(pos=(0.3, 0.0, 0.0)),
            "root_asset_offset": Offset(pos=(0.1, 0.0, 0.0)),
        },
    )

    output = target_asset_pose_in_root_asset_frame(cfg, env)(env, **cfg.params)
    torch.testing.assert_close(output, torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]))


def test_policy_observes_scene_geometry_and_directed_mating_pose() -> None:
    """Combine scene geometry with one directed mating-frame observation."""
    observations = FactoryVariantObservationsCfg()
    policy = observations.policy
    perception = observations.perception

    assert perception.scene_point_cloud.func is scene_point_cloud_b
    assert perception.scene_point_cloud.params == {
        "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
        "held_asset_cfg": SceneEntityCfg("held_asset"),
        "robot_asset_cfg": SceneEntityCfg("robot"),
        "fixed_num_points": 256,
        "held_num_points": 256,
        "robot_num_points": 256,
        "flatten": True,
    }
    assert perception.scene_point_cloud.history_length == 0
    assert policy.held_asset_in_fixed_asset_frame.func is target_asset_pose_in_root_asset_frame
    assert policy.held_asset_in_fixed_asset_frame.params == {
        "target_asset_cfg": SceneEntityCfg("held_asset"),
        "root_asset_cfg": SceneEntityCfg("fixed_asset"),
        "target_asset_offset": "held_align",
        "root_asset_offset": "fixed_tip",
    }
    assert policy.held_asset_in_fixed_asset_frame.history_length == 5
    assert policy.end_effector_vel_lin_ang_b.history_length == 5
    assert policy.joint_pos.history_length == 5
    assert policy.prev_action.history_length == 5
    assert policy.history_length is None
    assert not hasattr(policy, "end_effector_pose")
    assert not hasattr(policy, "fixed_asset_in_end_effector_frame")
    assert not hasattr(policy, "assembly_variant")


def test_factory_agent_routes_perception_through_point_cloud_encoder() -> None:
    """Keep geometry out of the state MLP and route it through the point-cloud encoder."""
    observations = FactoryVariantObservationsCfg()
    runner = FactoryVariantPPORunnerCfg()

    assert not hasattr(observations.policy, "scene_point_cloud")
    assert observations.perception.scene_point_cloud.func is scene_point_cloud_b
    assert runner.obs_groups.default == {
        "actor": ["policy", "perception"],
        "critic": ["policy", "perception"],
    }
    assert runner.actor.class_name.endswith(":SimBaModel")
    assert runner.critic.class_name.endswith(":SimBaModel")
    assert runner.actor.hidden_dim == 256
    assert runner.actor.num_blocks == 2
    assert runner.actor.expansion_factor == 4
    assert runner.actor.activation == "swish"
    assert set(runner.actor.encoder_cfg) == {"perception"}
    encoder_cfg = runner.actor.encoder_cfg["perception"]
    assert isinstance(encoder_cfg, SimBaModelCfg.MLPEncoderCfg)
    assert encoder_cfg.hidden_dims == [256]
    assert encoder_cfg.output_dim == 128
    assert encoder_cfg.activation == "elu"
    assert encoder_cfg.last_activation == "elu"
    assert not hasattr(runner.actor, "point_cloud_group")
    serialized_encoder = runner.to_dict()["actor"]["encoder_cfg"]["perception"]
    assert serialized_encoder["class_name"].endswith(":MLPEncoder")
    assert runner.algorithm.default.num_mini_batches == 4


def test_simba_model_combines_flattened_scene_mlp_with_residual_head() -> None:
    """Encode ordered scene points once before the SimBa residual head."""
    batch_size, num_clouds, points_per_cloud = 4, 3, 5
    state = torch.randn(batch_size, 7)
    points = torch.randn(batch_size, num_clouds, points_per_cloud, 3)
    observations = TensorDict({"policy": state, "perception": points.flatten(1)}, batch_size=[batch_size])
    model = SimBaModel(
        observations,
        {"actor": ["policy", "perception"]},
        "actor",
        output_dim=2,
        hidden_dim=16,
        num_blocks=2,
        expansion_factor=4,
        activation="swish",
        obs_normalization=False,
        encoder_cfg={
            "perception": {
                "class_name": MLPEncoder,
                "hidden_dims": [16],
                "output_dim": 6,
                "activation": "elu",
                "last_activation": "elu",
            }
        },
    )

    encoder = model.encoders["perception"]
    assert isinstance(encoder, MLPEncoder)
    assert encoder.mlp[0].weight.shape == (16, num_clouds * points_per_cloud * 3)
    assert encoder.mlp[2].weight.shape == (6, 16)
    assert isinstance(model.mlp, SimBaNetwork)
    assert sum(isinstance(module, SimBaBlock) for module in model.mlp) == 2
    torch.testing.assert_close(torch.jit.script(model.as_jit())(state, observations["perception"]), model(observations))


def test_simba_model_accepts_custom_encoder() -> None:
    """Keep the SimBa head independent of the observation encoder implementation."""

    class CustomEncoder(torch.nn.Module):
        def __init__(self, input_shape: tuple[int, ...], output_dim: int) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(int(np.prod(input_shape)), output_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x.flatten(start_dim=1))

    batch_size = 4
    observations = TensorDict(
        {"policy": torch.randn(batch_size, 7), "perception": torch.randn(batch_size, 2, 3)},
        batch_size=[batch_size],
    )
    model = SimBaModel(
        observations,
        {"critic": ["policy", "perception"]},
        "critic",
        output_dim=1,
        hidden_dim=16,
        encoder_cfg={"perception": {"class_name": CustomEncoder, "output_dim": 5}},
    )

    assert isinstance(model.encoders["perception"], CustomEncoder)
    assert model(observations).shape == (batch_size, 1)


@pytest.mark.parametrize(
    "distribution_class", ["GaussianDistribution", "HeteroscedasticGaussianDistribution", "BetaDistribution"]
)
@pytest.mark.parametrize("encoded", [True, False])
def test_simba_model_supports_stochastic_distribution_heads(distribution_class: str, encoded: bool) -> None:
    """Train stochastic heads and export their deterministic actions with the same encoder."""
    observations = TensorDict({"policy": torch.randn(4, 3), "perception": torch.randn(4, 6)}, batch_size=[4])
    model = SimBaModel(
        observations,
        {"actor": ["policy", "perception"] if encoded else ["policy"]},
        "actor",
        output_dim=2,
        hidden_dim=8,
        encoder_cfg={"perception": {"class_name": MLPEncoder, "hidden_dims": [8], "output_dim": 4}}
        if encoded
        else None,
        distribution_cfg={
            "class_name": distribution_class,
            "init_std": 0.3,
            "std_type": "log",
            "std_range": (0.05, 0.6),
        }
        if distribution_class != "BetaDistribution"
        else {"class_name": "BetaDistribution"},
    )

    actions = model(observations, stochastic_output=True)
    assert actions.shape == (4, 2)
    if distribution_class != "BetaDistribution":
        torch.testing.assert_close(model.output_std, torch.full_like(actions, 0.3))
    else:
        assert (actions.abs() <= 1.0).all()
    log_probability = model.get_output_log_prob(actions)
    assert torch.isfinite(log_probability).all()
    parameters = model.output_distribution_params
    torch.testing.assert_close(model.get_kl_divergence(parameters, parameters), torch.zeros(4))
    (-log_probability.mean()).backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    exported = torch.jit.script(model.as_jit())
    inputs = (observations["policy"], observations["perception"]) if encoded else (observations["policy"],)
    torch.testing.assert_close(exported(*inputs), model(observations))
    torch.testing.assert_close(model.as_onnx()(*inputs), model(observations))


def test_simba_model_accumulates_all_normalized_groups() -> None:
    """Keep passthrough and encoded observations on one committed rollout frame."""
    observations = TensorDict(
        {"policy": torch.arange(12, dtype=torch.float32).view(4, 3), "perception": torch.ones(4, 6)},
        batch_size=[4],
    )
    model = SimBaModel(
        observations,
        {"actor": ["policy", "perception"]},
        "actor",
        output_dim=2,
        hidden_dim=8,
        obs_normalization=True,
        encoder_normalization=True,
        encoder_cfg={"perception": {"class_name": MLPEncoder, "hidden_dims": [8], "output_dim": 4}},
    )

    model.accumulate_normalization(observations)
    assert model.obs_normalizer.count == 0
    assert model.encoder_normalizers["perception"].count == 0

    commit_normalization((model,))
    torch.testing.assert_close(model.obs_normalizer.mean, observations["policy"].mean(0))
    torch.testing.assert_close(model.encoder_normalizers["perception"].mean, observations["perception"].mean(0))


def test_scene_point_cloud_selects_live_variants_and_tracks_robot_links() -> None:
    """Transform all three ordered point segments into the robot root frame in one launch."""
    fixed_points = wp.array([[[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]], dtype=wp.vec3f, device="cpu")
    held_points = wp.array([[[0.0, 1.0, 0.0]], [[0.0, 2.0, 0.0]]], dtype=wp.vec3f, device="cpu")
    robot_points = wp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], dtype=wp.vec3f, device="cpu")
    robot_body_ids = wp.array([0, 1], dtype=wp.int32, device="cpu")
    variant_ids = wp.array([0, 1], dtype=wp.int32, device="cpu")
    fixed_poses = wp.array(
        [[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], [[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]],
        dtype=wp.transformf,
        device="cpu",
    )
    held_poses = wp.array(
        [[[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 1.0]], [[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 1.0]]],
        dtype=wp.transformf,
        device="cpu",
    )
    robot_poses = wp.array(
        [
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            [[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        ],
        dtype=wp.transformf,
        device="cpu",
    )
    root_poses = wp.array(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        dtype=wp.transformf,
        device="cpu",
    )
    output = wp.empty((2, 4), dtype=wp.vec3f, device="cpu")

    wp.launch(
        _scene_point_cloud_in_root_frame,
        dim=(2, 4),
        inputs=[
            fixed_points,
            held_points,
            robot_points,
            robot_body_ids,
            variant_ids,
            fixed_poses,
            held_poses,
            robot_poses,
            root_poses,
            wp.vec3i(1, 1, 2),
        ],
        outputs=[output],
        device="cpu",
    )

    expected = torch.tensor(
        [
            [[11.0, 0.0, 0.0], [0.0, 11.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 2.0]],
            [[11.0, -1.0, 0.0], [-1.0, 11.0, 0.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 2.0]],
        ]
    )
    torch.testing.assert_close(wp.to_torch(output), expected)


def test_articulation_mesh_queries_resolve_clone_sources(monkeypatch) -> None:
    """Pass clone expressions through the source resolver before querying USD."""
    asset_path = "/World/envs/env_[^/]+/Robot"
    body_path = f"{asset_path}/Geometry/panda_link0"
    resolved_paths = []

    def resolve(path_expr, predicate, expected_num_matches):
        assert path_expr == asset_path
        assert expected_num_matches == 1
        return [(object(), body_path)]

    class ResolvedBody(RuntimeError):
        pass

    def stop_after_resolution(num_envs, prim_path_pattern, **kwargs):
        resolved_paths.append(prim_path_pattern)
        raise ResolvedBody

    monkeypatch.setattr(factory_collision_analyzer, "resolve_matching_prims_from_source", resolve)
    monkeypatch.setattr(factory_collision_analyzer, "RigidObjectHasher", stop_after_resolution)
    monkeypatch.setattr(factory_observations, "resolve_matching_prims_from_source", resolve)
    monkeypatch.setattr(factory_rigid_object_hasher, "RigidObjectHasher", stop_after_resolution)

    asset = SimpleNamespace(
        body_names=["panda_link0"],
        cfg=SimpleNamespace(prim_path=asset_path),
    )
    env = SimpleNamespace(num_envs=4, device="cpu", scene={"robot": asset})
    analyzer_cfg = SimpleNamespace(
        asset_cfg=SimpleNamespace(name="robot", body_names=None),
        obstacle_cfgs=(),
    )
    with pytest.raises(ResolvedBody):
        factory_collision_analyzer.CollisionAnalyzer(analyzer_cfg, env)

    asset_cfg = SimpleNamespace(body_ids=[0])
    with pytest.raises(ResolvedBody):
        factory_observations._sample_articulation_points(env, asset, asset_cfg, num_points=1)

    assert resolved_paths == [body_path, body_path]


def test_velocity_observation_caches_resolved_assets() -> None:
    """Resolve velocity observation inputs once without changing its output."""
    half_sqrt_two = 0.5**0.5
    target_pose = np.array(
        [
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, half_sqrt_two, half_sqrt_two],
            ],
        ],
        dtype=np.float32,
    )
    target_velocity = np.array(
        [
            [[0.0] * 6, [1.0, 2.0, 3.0, 0.0, 0.0, 2.0]],
            [[0.0] * 6, [1.0, 2.0, 3.0, 0.0, 0.0, 2.0]],
        ],
        dtype=np.float32,
    )
    root_pose = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, half_sqrt_two, half_sqrt_two],
        ],
        dtype=np.float32,
    )
    scene_reads: list[str] = []

    class Scene(dict):
        def __getitem__(self, name: str):
            scene_reads.append(name)
            return super().__getitem__(name)

    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        scene=Scene(
            target=SimpleNamespace(
                data=SimpleNamespace(
                    body_com_vel_w=SimpleNamespace(
                        warp=wp.array(target_velocity, dtype=wp.spatial_vectorf, device="cpu")
                    ),
                    body_link_pose_w=SimpleNamespace(warp=wp.array(target_pose, dtype=wp.transformf, device="cpu")),
                )
            ),
            root=SimpleNamespace(
                data=SimpleNamespace(
                    root_link_pose_w=SimpleNamespace(warp=wp.array(root_pose, dtype=wp.transformf, device="cpu"))
                )
            ),
        ),
    )
    cfg = ObservationTermCfg(
        func=asset_link_velocity_in_root_asset_frame,
        params={
            "target_asset_cfg": SceneEntityCfg("target", body_ids=[1]),
            "root_asset_cfg": SceneEntityCfg("root"),
            "target_asset_offset": Offset(pos=(0.5, 0.0, 0.0)),
        },
    )

    term = asset_link_velocity_in_root_asset_frame(cfg, env)
    assert isinstance(term, ManagerTermBase)
    expected = torch.tensor([[1.0, 3.0, 3.0, 0.0, 0.0, 2.0], [2.0, 0.0, 3.0, 0.0, 0.0, 2.0]])
    for _ in range(2):
        torch.testing.assert_close(term(env, **cfg.params), expected, atol=1.0e-6, rtol=1.0e-6)

    assert scene_reads == ["target", "root"]


class _StateAsset(_MeshAsset):
    def __init__(self):
        super().__init__(torch.tensor([2, 7], dtype=torch.int32))
        self.data = SimpleNamespace(root_state_w=wp.array(np.arange(26, dtype=np.float32).reshape(2, 13), device="cpu"))
        self.calls: list[str] = []

    def write_mesh_variant_to_sim(self, variant_ids: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.calls.append("mesh")
        super().write_mesh_variant_to_sim(variant_ids, env_ids)

    def write_root_state_to_sim(self, root_state: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.calls.append("root")
        self.written_root_state = root_state


def test_reset_state_restores_mesh_before_pose() -> None:
    """Carry mesh identity through the accumulator's flat state table."""
    asset = _StateAsset()
    scene = SimpleNamespace(
        _articulations={},
        _rigid_objects={"object": asset},
        env_origins=torch.zeros((2, 3)),
    )
    env = SimpleNamespace(scene=scene)
    env_ids = torch.arange(2)

    state = reset_state.get_reset_state(env, env_ids, ["object"])
    torch.testing.assert_close(state[:, 0], torch.tensor([2.0, 7.0]))
    state[:, 0] = torch.tensor([4.0, 9.0])
    reset_state.set_reset_state(env, state, env_ids, ["object"])

    assert asset.calls == ["mesh", "root"]
    torch.testing.assert_close(asset.mesh_variant_ids.torch, torch.tensor([4, 9], dtype=torch.int32))


def test_settled_pose_bank_steps_only_during_bootstrap(monkeypatch) -> None:
    """Replace live-reset stepping with a temporary per-variant pose bank."""
    poses = torch.zeros((4, 7))
    poses[:, 6] = 1.0
    velocities = torch.ones((4, 6))

    class Asset:
        num_mesh_variants = 2
        mesh_variant_ids = SimpleNamespace(torch=torch.zeros(4, dtype=torch.int32))
        data = SimpleNamespace(
            root_link_pose_w=SimpleNamespace(torch=poses),
            root_com_vel_w=SimpleNamespace(torch=velocities),
        )

        def write_mesh_variant_to_sim(self, variant_ids: torch.Tensor, env_ids: torch.Tensor) -> None:
            self.mesh_variant_ids.torch[env_ids] = variant_ids

        def write_root_link_pose_to_sim(self, pose: torch.Tensor, env_ids: torch.Tensor) -> None:
            poses[env_ids] = pose

        def write_root_com_velocity_to_sim(self, velocity: torch.Tensor, env_ids: torch.Tensor) -> None:
            velocities[env_ids] = velocity

    held_asset = Asset()

    def drop(_env, env_ids: torch.Tensor) -> None:
        ids = held_asset.mesh_variant_ids.torch[env_ids].float()
        poses[env_ids, 0] = _env.scene.env_origins[env_ids, 0] + ids
        poses[env_ids, 2] = 0.05

    class Scene(dict):
        _articulations = {}
        _rigid_objects = {"held_asset": held_asset}
        env_origins = torch.zeros((4, 3))
        env_origins[:, 0] = torch.arange(4, dtype=torch.float32)

        def update(self, dt: float) -> None:
            pass

    class Sim:
        physics_manager = SimpleNamespace(handles_decimation=lambda: True)
        steps = 0

        def step(self, render: bool) -> None:
            self.steps += 1
            poses[:, 2] -= 0.01

    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        scene=Scene(held_asset=held_asset),
        sim=Sim(),
        cfg=SimpleNamespace(decimation=4),
        step_dt=0.04,
    )
    cfg = EventTermCfg(
        func=factory_events.sample_settled_asset_pose,
        mode="reset",
        params={
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "drop_term": EventTermCfg(func=drop, mode="reset"),
            "scene_assets": ["held_asset"],
            "num_steps": 2,
        },
    )

    held_asset.mesh_variant_ids.torch[:] = torch.tensor([1, 0, 1, 0])
    original_poses = poses.clone()
    original_velocities = velocities.clone()
    original_variants = held_asset.mesh_variant_ids.torch.clone()
    monkeypatch.setattr(factory_events.reset_state, "get_reset_state", lambda *args, **kwargs: torch.empty(0))

    def restore(*args, **kwargs) -> None:
        poses.copy_(original_poses)
        velocities.copy_(original_velocities)
        held_asset.mesh_variant_ids.torch.copy_(original_variants)

    monkeypatch.setattr(factory_events.reset_state, "set_reset_state", restore)
    term = factory_events.sample_settled_asset_pose(cfg, env)
    term(env, torch.tensor([0, 2]), **cfg.params)

    assert env.sim.steps == 2
    torch.testing.assert_close(held_asset.mesh_variant_ids.torch, original_variants)
    torch.testing.assert_close(poses[[1, 3]], original_poses[[1, 3]])
    torch.testing.assert_close(poses[[0, 2], 0] - env.scene.env_origins[[0, 2], 0], torch.ones(2))
    torch.testing.assert_close(poses[[0, 2], 2], torch.full((2,), 0.03))
    torch.testing.assert_close(velocities[[0, 2]], torch.zeros((2, 6)))
    torch.testing.assert_close(velocities[[1, 3]], original_velocities[[1, 3]])

    held_asset.mesh_variant_ids.torch[:] = torch.tensor([0, 1, 0, 1])
    term(env, torch.arange(4), **cfg.params)
    assert env.sim.steps == 2
    torch.testing.assert_close(poses[:, 0] - env.scene.env_origins[:, 0], torch.tensor([0.0, 1.0, 0.0, 1.0]))
    torch.testing.assert_close(poses[:, 2], torch.full((4,), 0.03))
    torch.testing.assert_close(velocities, torch.zeros_like(velocities))


def test_reset_table_tiles_the_label_asset_grid() -> None:
    """Keep enough production states to cover every reset-label and asset cell."""
    reset_choice = VARIANT_ACCUMULATOR_RESET.params["reset_term"].params["terms"]["reset_strategies"]
    start_pick = reset_choice.params["terms"]["start_pick"]
    num_cells = len(reset_choice.params["terms"]) * len(ASSEMBLY_VARIANTS)
    assert VARIANT_ACCUMULATOR_RESET.params["state_table_size"] >= num_cells
    assert set(reset_choice.params) == {"terms"}
    assert "settling_term" not in VARIANT_ACCUMULATOR_RESET.params
    assert start_pick.params["terms"]["reset_held_asset"].func is factory_events.sample_settled_asset_pose
    assert start_pick.params["terms"]["grasp_held_asset"].params["open_gripper"] is True
    assert not {
        "state_tag_names_bind",
        "state_tag_indices_bind",
        "state_tag_weight_bind",
    }.intersection(VARIANT_ACCUMULATOR_RESET.params)


def test_start_pick_opens_both_gripper_fingers(monkeypatch) -> None:
    """The pre-pick gripper must clear the held asset before collision validation."""
    joint_pos = torch.tensor([[0.005, 0.006], [0.007, 0.008], [0.009, 0.010]])
    limits = torch.tensor([[[0.0, 0.04], [0.0, 0.04]]] * len(joint_pos))
    written = []
    robot = SimpleNamespace(
        data=SimpleNamespace(joint_pos=joint_pos, joint_pos_limits=limits),
        write_joint_position_to_sim=lambda positions, joint_ids, env_ids: written.append(
            (positions.clone(), joint_ids, env_ids.clone())
        ),
    )
    env = SimpleNamespace(scene={"robot": robot}, device="cpu")
    env_ids = torch.tensor([0, 2])
    robot_cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
    monkeypatch.setattr(factory_events.wp, "to_torch", lambda tensor: tensor)

    factory_events.grasp_variant_held_asset(env, env_ids, robot_cfg, open_gripper=True)

    assert len(written) == 1
    positions, joint_ids, written_env_ids = written[0]
    torch.testing.assert_close(positions, limits[env_ids, :, 1])
    assert joint_ids == robot_cfg.joint_ids
    torch.testing.assert_close(written_env_ids, env_ids)


def test_accumulator_starts_without_an_assigned_slot() -> None:
    """Do not record the first reset as a failure against slot zero."""
    cfg = SimpleNamespace(
        params={
            "acceptance_conditions": {},
            "reset_assets": [],
            "state_table_size": 1,
            "sampling": SamplerCfg(strategies=[UniformSamplingStrategyCfg()]),
            "success_monitor_cfg": SuccessMonitorCfg(),
        }
    )
    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        scene=SimpleNamespace(_articulations={}, _rigid_objects={}),
    )
    accumulator = variant_reset_accumulator(cfg, env)
    assert torch.all(accumulator.sampled_slots == -1)


def test_accumulator_soft_balances_and_removes_precollection_terms(monkeypatch) -> None:
    """Bias collection toward sparse cells, then discard the one-shot term tree."""

    class Variants:
        variant_names = ("asset_a", "asset_b")
        variant_ids = torch.zeros(1, dtype=torch.int32)
        mesh_variant_ids = torch.arange(2, dtype=torch.long)
        num_variants = 2

        def prepare(self, variant_ids: torch.Tensor) -> None:
            self.variant_ids.copy_(variant_ids)

    class Reset:
        def __init__(self, choice: PreparedTermChoice):
            self.terms = {"reset_strategies": SimpleNamespace(func=choice)}
            self.is_valid = torch.ones(1, dtype=torch.bool)

        def __call__(self, env, env_ids: torch.Tensor) -> None:
            pass

    variants = Variants()
    choice = PreparedTermChoice.__new__(PreparedTermChoice)
    choice.term_samples = torch.zeros(1, dtype=torch.long)
    choice._next_samples = torch.zeros(1, dtype=torch.long)
    choice.term_partitions = {"start_pick": SimpleNamespace()}
    reset_term = SimpleNamespace(func=Reset(choice), params={})
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=variants)),
    )
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.policy_branch = None
    accumulator._variant_context_name = "assembly_variants"
    accumulator._tag_term_name = "reset_strategies"
    accumulator._state_target_size = 3
    accumulator.cfg = SimpleNamespace(params={"reset_term": reset_term})
    accumulator.acceptance_conditions = {}
    accumulator.reset_assets = []
    accumulator.state_tag_names = []
    accumulator.variant_names = ()
    accumulator.state_data = torch.zeros((3, 1))
    accumulator.state_cell_indices = torch.full((3,), -1, dtype=torch.long)
    accumulator.precollecting_phase = True

    planned_cells = iter((0, 1, 0))
    sampling_weights = []

    def sample(weights: torch.Tensor, num_samples: int, replacement: bool) -> torch.Tensor:
        assert num_samples == 1
        assert replacement
        sampling_weights.append(weights.clone())
        return torch.tensor([next(planned_cells)])

    monkeypatch.setattr(torch, "multinomial", sample)
    monkeypatch.setattr(reset_state, "get_reset_state", lambda *args, **kwargs: torch.ones((1, 1)))
    accumulator._precollect(env, reset_term)

    torch.testing.assert_close(sampling_weights[0], torch.ones(2))
    assert 0.0 < sampling_weights[1][0] < sampling_weights[1][1]
    assert "reset_term" not in accumulator.cfg.params
    assert inspect.signature(variant_reset_accumulator.__call__).parameters["reset_term"].default is None
    assert not hasattr(PreparedTermChoice, "release_temporary_state")
    assert not hasattr(ChainedResetTerms, "release_temporary_state")
    assert not hasattr(factory_events.sample_settled_asset_pose, "release_temporary_state")
    assert not accumulator.precollecting_phase


def test_accumulator_reports_adaptive_cell_probabilities() -> None:
    """Report the effective curriculum distribution instead of flattening every grid cell."""
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.policy_branch = None
    accumulator.state_cell_indices = torch.arange(6).repeat_interleave(4)
    weights = torch.tensor([20.0, 1.0, 1.0, 1.0] * 6)
    weights[4:8] = 1.0
    probabilities = weights / weights.sum()
    sampled: dict[str, torch.Tensor] = {}

    def sample(probs: torch.Tensor, count: int) -> torch.Tensor:
        sampled["probabilities"] = probs.clone()
        return torch.multinomial(probs, count, replacement=True)

    accumulator._sampler = SimpleNamespace(
        probabilities=lambda: probabilities,
        sample=sample,
    )
    accumulator.precollecting_phase = False
    accumulator._requested_reset_assets = []
    accumulator.reset_assets = []
    accumulator.state_data = torch.empty((24, 0))
    accumulator.sampled_slots = torch.full((8,), -1, dtype=torch.long)
    accumulator.sampled_cells = torch.full_like(accumulator.sampled_slots, -1)
    accumulator._num_cells = 6
    accumulator._num_variants = 3
    accumulator.state_tag_names = ["reset_a", "reset_b"]
    accumulator.variant_names = ("asset_a", "asset_b", "asset_c")
    accumulator.cell_success_rate = torch.empty((2, 3))
    accumulator.cell_probabilities = torch.empty((2, 3))
    accumulator.success_monitor = SimpleNamespace(
        success_buf=torch.zeros((24, 1)),
        success_size=torch.zeros(24, dtype=torch.long),
        get_mean_success_rate=lambda: 0.0,
    )
    env = SimpleNamespace(
        num_envs=8,
        device="cpu",
        scene=SimpleNamespace(_articulations={}, _rigid_objects={}),
        termination_manager=SimpleNamespace(
            get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace(is_success=torch.zeros(8, dtype=torch.bool)))
        ),
        extras={},
    )

    torch.manual_seed(7)
    accumulator(
        env,
        torch.arange(8),
        None,
        [],
        {},
        24,
        SuccessMonitorCfg(),
        SamplerCfg(),
        report=True,
    )

    expected = torch.zeros(6).scatter_add_(0, accumulator.state_cell_indices, sampled["probabilities"]).view(2, 3)
    actual = env.extras["heatmap"]["Metrics/ResetProbs"]["values"]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(sampled["probabilities"][0] / sampled["probabilities"][1], torch.tensor(20.0))
    assert not torch.allclose(actual, torch.full_like(actual, 1.0 / 6))
    torch.testing.assert_close(actual.sum(dim=1), torch.full((2,), 1.0 / 2), atol=2e-4, rtol=0.0)
    torch.testing.assert_close(actual.sum(dim=0), torch.full((3,), 1.0 / 3))


@pytest.mark.parametrize("cell_indices", ([0, 1], [0, 2], [0, 3]))
def test_accumulator_samples_with_empty_reset_cells(cell_indices: list[int]) -> None:
    """Empty reset cells, rows, or variant columns must not make probabilities nonfinite."""
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.policy_branch = None
    accumulator._num_cells = 4
    accumulator.state_cell_indices = torch.tensor(cell_indices)
    accumulator.cell_probabilities = torch.empty((2, 2))
    accumulator._sampler = SimpleNamespace(
        probabilities=lambda: torch.tensor([0.75, 0.25]),
        sample=lambda probabilities, count: torch.multinomial(probabilities, count, replacement=True),
    )

    probabilities, slots = accumulator._sample_marginally_balanced(8)

    assert slots.shape == (8,)
    assert torch.isfinite(probabilities).all()
    torch.testing.assert_close(probabilities, torch.tensor([0.5, 0.5]))
    expected_cells = torch.zeros((2, 2))
    expected_cells.flatten()[cell_indices] = 0.5
    torch.testing.assert_close(accumulator.cell_probabilities, expected_cells)


def test_accumulator_success_grid_pools_outcomes_by_label_and_asset() -> None:
    """Compute each grid cell from the episodes actually measured in that cell."""
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.policy_branch = None
    accumulator.state_cell_indices = torch.tensor([0, 0, 1, 2, 3, 3])
    accumulator._num_cells = 4
    accumulator.cell_success_rate = torch.empty((2, 2))
    accumulator.success_monitor = SimpleNamespace(
        success_buf=torch.tensor(
            [
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        success_size=torch.tensor([3, 1, 1, 0, 2, 2]),
    )

    accumulator._update_cell_success_rate()

    torch.testing.assert_close(accumulator.cell_success_rate[0], torch.tensor([0.5, 1.0]))
    assert torch.isnan(accumulator.cell_success_rate[1, 0])
    torch.testing.assert_close(accumulator.cell_success_rate[1, 1], torch.tensor(0.25))


def test_accumulator_success_monitor_tracks_every_state_slot() -> None:
    """Give every stored pose an independent curriculum history."""

    class Monitor:
        def __init__(self, cfg, num_partitions: int, partition_size: int, device: str):
            self.partition_size = partition_size
            self.success_rate = torch.zeros(num_partitions * partition_size, device=device)

    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.policy_branch = None
    accumulator.precollecting_phase = False
    accumulator._requested_reset_assets = []
    accumulator.reset_assets = []
    accumulator.state_data = torch.empty((24, 0))
    accumulator.sampled_slots = torch.full((8,), -1, dtype=torch.long)
    accumulator.success_monitor = None
    accumulator._success_monitor_cfg = SimpleNamespace(class_type=Monitor)
    env = SimpleNamespace(
        device="cpu",
        termination_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace())),
    )

    accumulator(env, torch.empty(0, dtype=torch.long), [], {}, 24, SuccessMonitorCfg(), SamplerCfg())

    assert accumulator.success_monitor.partition_size == 24
    assert accumulator.monitor_success_rate is accumulator.success_monitor.success_rate
    assert "synchronize" not in variant_reset_accumulator.__dict__


def test_accumulator_tracks_state_and_visual_outcomes_without_changing_sampling(monkeypatch) -> None:
    """The same bank slot has independent reporting histories, with unchanged SGS outcomes."""
    from isaaclab_tasks.utils.success_monitor import SuccessMonitor

    cfg = SuccessMonitorCfg(class_type=SuccessMonitor, monitored_history_len=3)
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.precollecting_phase = False
    accumulator._requested_reset_assets = accumulator.reset_assets = []
    accumulator.state_data = torch.empty((4, 0))
    accumulator.state_cell_indices = torch.arange(4)
    accumulator.sampled_slots = torch.tensor([0, 0, 1, 1, 3, 3])
    accumulator.sampled_cells = accumulator.sampled_slots.clone()
    accumulator.policy_branch = torch.tensor([False, True, False, True, False, True])
    accumulator.policy_success_monitor = None
    accumulator._success_monitor_cfg = cfg
    accumulator.success_monitor = SuccessMonitor(cfg, 1, 4, "cpu")
    accumulator._num_cells = 4
    accumulator._num_variants = 2
    accumulator.state_tag_names = ["reset_a", "reset_b"]
    accumulator.variant_names = ("asset_a", "asset_b")
    accumulator.cell_success_rate = torch.empty((2, 2))
    accumulator.cell_probabilities = torch.full((2, 2), 0.25)
    accumulator._sampler = SimpleNamespace()
    accumulator._sample_marginally_balanced = lambda n: (None, torch.zeros(n, dtype=torch.long))
    successes = torch.tensor([True, False, True, True, False, True])
    env = SimpleNamespace(
        num_envs=6,
        device="cpu",
        extras={},
        termination_manager=SimpleNamespace(
            get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace(is_success=successes))
        ),
    )
    monkeypatch.setattr(reset_state, "set_reset_state", lambda *args, **kwargs: None)
    accumulator(env, torch.arange(6), [], {}, 4, cfg, SamplerCfg(), report=True)
    torch.testing.assert_close(accumulator.success_monitor.success_size, torch.tensor([2, 2, 0, 2]))
    torch.testing.assert_close(accumulator.success_monitor.success_rate, torch.tensor([0.5, 1.0, 0.0, 0.5]))
    heatmaps = env.extras["heatmap"]
    assert "Metrics/ResetSuccessRate" not in heatmaps
    for name, expected in (
        ("Metrics/Visual_ResetSuccessRate", [[1, 1], [0, 0]]),
        ("Metrics/State_ResetBankSuccessRate", [[0, 1], [0, 1]]),
    ):
        data = heatmaps[name]
        torch.testing.assert_close(data["numerator"], torch.tensor(expected, dtype=torch.float))
        torch.testing.assert_close(data["denominator"], torch.tensor([[1, 1], [0, 1]], dtype=torch.float))
        assert data["mean_metric"] == name + "_Mean"


@pytest.mark.parametrize(
    "name,order",
    [
        ("rod_insert_12mm", 16),
        ("rod_insert_16mm", 16),
        ("peg_insert_4mm", 8),
        ("peg_insert_8mm", 4),
        ("peg_insert_12mm", 4),
        ("peg_insert_16mm", 4),
        ("usba", 1),
    ],
)
def test_factory_symmetry_groups_preserve_pose_and_point_features(name: str, order: int) -> None:
    """Equivalent authored frames must preserve both teacher branches together."""
    from isaaclab_tasks.contrib.nist.config.agents.models import PointSetEncoder, SymmetryPoseEncoder
    from isaaclab_tasks.contrib.nist.symmetry import (
        factory_symmetry,
        symmetry_complete_points,
        symmetry_pose_candidates,
        symmetry_rotations,
    )

    torch.manual_seed(42)
    spec = factory_symmetry(name)
    group = symmetry_rotations(spec)
    assert len(group) == order
    torch.testing.assert_close(torch.det(group), torch.ones(order))
    samples = torch.randn(256, 3) * 0.02
    points = symmetry_complete_points(samples, spec)
    center = torch.tensor(spec.center)
    position = torch.tensor([[0.3, -0.1, 0.2]])
    rotation = math_utils.matrix_from_quat(
        math_utils.quat_from_euler_xyz(torch.tensor([0.7]), torch.tensor([-0.2]), torch.tensor([0.5]))
    )
    pose_encoder = SymmetryPoseEncoder((5, order, 10), 8)
    point_encoder = PointSetEncoder((768, 3), 8)
    others = torch.randn(1, 256, 3)

    def encode(p, r):
        candidates = symmetry_pose_candidates(p, r, center[None], group[None], torch.ones(1, order))
        cloud = points @ r[0].T + p
        observation = torch.cat((others, cloud[None], others), dim=1)
        return pose_encoder(candidates[:, None].expand(-1, 5, -1, -1)), point_encoder(observation)

    expected = encode(position, rotation)
    for transform in group:
        new_rotation = rotation @ transform
        new_position = position + (rotation @ (center - transform @ center)[None, :, None]).squeeze(-1)
        actual = encode(new_position, new_rotation)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
        transformed = (points - center) @ transform.T + center
        assert (
            torch.cdist(points[None], transformed[None], compute_mode="donot_use_mm_for_euclid_dist").amin(-1).max()
            < 1e-6
        )


def test_factory_symmetry_encoders_ignore_order_and_padding_but_keep_geometry() -> None:
    """Permutation/padding are irrelevant; a non-square peg quarter-turn is not."""
    from isaaclab_tasks.contrib.nist.config.agents.models import PointSetEncoder, SymmetryPoseEncoder
    from isaaclab_tasks.contrib.nist.symmetry import factory_symmetry, symmetry_pose_candidates, symmetry_rotations

    torch.manual_seed(7)
    point_encoder = PointSetEncoder((768, 3), 8)
    points = torch.randn(2, 768, 3)
    shuffled = torch.cat([block[:, torch.randperm(256)] for block in points.split(256, dim=1)], dim=1)
    torch.testing.assert_close(point_encoder(points), point_encoder(shuffled))
    group = symmetry_rotations(factory_symmetry("peg_insert_12mm"))
    rotations = torch.eye(3).repeat(1, 16, 1, 1)
    rotations[:, : len(group)] = group
    mask = torch.zeros(1, 16)
    mask[:, : len(group)] = 1
    candidates = symmetry_pose_candidates(torch.zeros(1, 3), torch.eye(3)[None], torch.zeros(1, 3), rotations, mask)
    encoder = SymmetryPoseEncoder((16, 10), 8)
    expected = encoder(candidates)
    changed = candidates.clone()
    changed[:, len(group) :, :9] = 100 * torch.randn_like(changed[:, len(group) :, :9])
    torch.testing.assert_close(encoder(changed[:, torch.randperm(16)]), expected)
    quarter_turn = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    turned = symmetry_pose_candidates(torch.zeros(1, 3), quarter_turn[None], torch.zeros(1, 3), rotations, mask)
    assert not torch.allclose(encoder(turned), expected, atol=1e-5)
    encoder(candidates).square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())


def test_factory_symmetry_configuration_is_opt_in_and_uses_one_group_order() -> None:
    from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import FactorySymmetryPPORunnerCfg
    from isaaclab_tasks.contrib.nist.factory_symmetry_env_cfg import FactorySymmetryEnvCfg
    from isaaclab_tasks.contrib.nist.symmetry import factory_symmetry, symmetry_complete_points

    original = FactoryVariantEnvCfg()
    from isaaclab_tasks.contrib.nist.factory_symmetry_env_cfg import FactorySymmetryBaselineEnvCfg

    baseline = FactorySymmetryBaselineEnvCfg()
    assert baseline.observations.policy.held_asset_in_fixed_asset_frame is not None
    assert baseline.observations.perception.scene_point_cloud.params["flatten"]
    for suffix, config_name, runner_name in (
        ("Symmetry", "FactorySymmetryEnvCfg", "FactorySymmetryPPORunnerCfg"),
        ("Symmetry-Baseline", "FactorySymmetryBaselineEnvCfg", "FactoryVariantPPORunnerCfg"),
    ):
        spec = gym.spec(f"IsaacContrib-Factory-Variant-{suffix}-Franka")
        assert spec.kwargs["env_cfg_entry_point"].endswith(f":{config_name}")
        assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(f":{runner_name}")
    cfg = FactorySymmetryEnvCfg(rod_axial_samples=16)
    assert baseline.terminations.to_dict() == cfg.terminations.to_dict()
    assert original.observations.policy.held_asset_in_fixed_asset_frame is not None
    assert original.observations.perception.scene_point_cloud.params["flatten"]
    assert cfg.observations.policy.held_asset_in_fixed_asset_frame is None
    assert cfg.observations.alignment.pose.params["rod_axial_samples"] == 16
    assert cfg.observations.perception.scene_point_cloud.params["held_symmetry_axial_samples"] == 16
    assert not cfg.observations.perception.scene_point_cloud.params["flatten"]
    runner = FactorySymmetryPPORunnerCfg()
    assert not runner.actor.encoder_normalization
    assert set(runner.actor.encoder_cfg) == {"perception", "alignment"}
    for model in (runner.actor, runner.critic):
        assert model.encoder_cfg["perception"].training_chunk_size == 512
        assert model.encoder_cfg["alignment"].training_chunk_size == 2048
        assert all(encoder.compile_training for encoder in model.encoder_cfg.values())
    for encoder in (SimBaModelCfg.PointSetEncoderCfg(), SimBaModelCfg.SymmetryPoseEncoderCfg()):
        assert encoder.training_chunk_size is None
        assert not encoder.compile_training
    with pytest.raises(ValueError, match="divisible"):
        symmetry_complete_points(torch.zeros(255, 3), factory_symmetry("rod_insert_12mm"))


@pytest.mark.parametrize("shape", [(12, 3), (12, 4), (5, 16, 10), (5, 32, 10)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_factory_symmetry_training_chunks_preserve_gradients_checkpoints_and_export(shape, device) -> None:
    """Chunk remainders, masks, and compilation preserve the eager encoder contract."""
    from isaaclab_tasks.contrib.nist.config.agents.models import PointSetEncoder, SymmetryPoseEncoder

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required to exercise the compiled training path.")
    torch.manual_seed(14)
    kwargs = {"point_counts": (4, 4, 4)} if len(shape) == 2 else {}
    encoder_class = PointSetEncoder if len(shape) == 2 else SymmetryPoseEncoder
    eager = encoder_class(shape, output_dim=8, **kwargs).to(device)
    training = encoder_class(shape, output_dim=8, training_chunk_size=3, compile_training=True, **kwargs).to(device)
    training.load_state_dict(eager.state_dict(), strict=True)
    inputs = torch.randn(7, *shape, device=device)
    if shape[-1] in (4, 10):
        inputs[..., -1] = torch.randint(0, 2, inputs[..., -1].shape, device=device)
        inputs[0, ..., -1] = 0  # Empty roles/history must remain finite.
    eager_inputs = inputs.clone().requires_grad_()
    training_inputs = inputs.clone().requires_grad_()
    expected = eager(eager_inputs)
    actual = training(training_inputs)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=1e-4)
    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(training_inputs.grad, eager_inputs.grad, atol=3e-5, rtol=1e-4)
    for original, optimized in zip(eager.parameters(), training.parameters(), strict=True):
        torch.testing.assert_close(optimized.grad, original.grad, atol=3e-5, rtol=1e-4)

    # A warmed compiled callable must not become a parameter or leak into export.
    assert training.state_dict().keys() == eager.state_dict().keys()
    eager.load_state_dict(training.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(training(inputs), eager(inputs))
        exported = torch.jit.script(copy.deepcopy(training).eval())
        torch.testing.assert_close(exported(inputs), eager(inputs))


@pytest.mark.parametrize("chunk_size,compile_training", [(0, False), (-1, False), (None, True)])
def test_factory_symmetry_training_rejects_invalid_execution_settings(chunk_size, compile_training) -> None:
    from isaaclab_tasks.contrib.nist.config.agents.models import PointSetEncoder, SymmetryPoseEncoder

    for encoder_class, shape in ((PointSetEncoder, (768, 3)), (SymmetryPoseEncoder, (5, 32, 10))):
        with pytest.raises(ValueError, match="training_chunk_size"):
            encoder_class(shape, training_chunk_size=chunk_size, compile_training=compile_training)


def test_factory_symmetry_teacher_preserves_actions_under_group_transform() -> None:
    """Both input branches and five-frame histories must agree through the policy head."""
    from isaaclab_tasks.contrib.nist.config.agents.models import PointSetEncoder, SymmetryPoseEncoder
    from isaaclab_tasks.contrib.nist.symmetry import (
        factory_symmetry,
        symmetry_complete_points,
        symmetry_pose_candidates,
        symmetry_rotations,
    )

    torch.manual_seed(12)
    spec = factory_symmetry("rod_insert_12mm")
    group = symmetry_rotations(spec)
    center = torch.tensor(spec.center)
    raw = torch.randn(256, 3) * 0.02
    local = symmetry_complete_points(raw, spec)
    transform = group[-1]
    rotation = torch.stack([torch.eye(3), transform])
    position = center - (rotation @ center[:, None]).squeeze(-1)
    candidates = symmetry_pose_candidates(
        position, rotation, center.expand(2, -1), group.expand(2, -1, -1, -1), torch.ones(2, len(group))
    )
    cloud = local[None] @ rotation.transpose(-1, -2) + position[:, None]
    fixed_robot = torch.randn(1, 256, 3).expand(2, -1, -1)
    obs = TensorDict(
        {
            "policy": torch.zeros(2, 115),
            "perception": torch.cat([fixed_robot, cloud, fixed_robot], dim=1),
            "alignment": candidates[:, None].expand(-1, 5, -1, -1),
        },
        batch_size=[2],
    )
    model = SimBaModel(
        obs,
        {"actor": list(obs.keys())},
        "actor",
        8,
        hidden_dim=16,
        obs_normalization=True,
        encoder_cfg={
            "perception": {"class_name": PointSetEncoder, "output_dim": 8},
            "alignment": {"class_name": SymmetryPoseEncoder, "output_dim": 8},
        },
    )
    model.update_normalization(obs)
    output = model(obs)
    torch.testing.assert_close(output[0], output[1], atol=2e-6, rtol=1e-5)
    # Negative control: the old permanently sampled cloud is not a symmetry-complete set.
    transformed_raw = (raw - center) @ transform.T + center
    assert torch.cdist(raw, transformed_raw, compute_mode="donot_use_mm_for_euclid_dist").amin(-1).max() > 0.001


@pytest.mark.parametrize(
    "name,yaw,flipped,z,xy,expected",
    [
        ("rod_insert_12mm", 0.73, False, 0.0, 0.0, True),
        ("rod_insert_16mm", 0.73, True, 0.0, 0.0, True),
        ("peg_insert_12mm", np.pi, True, 0.0, 0.0, True),
        ("peg_insert_16mm", np.pi / 2, False, 0.0, 0.0, False),
        ("peg_insert_8mm", np.pi / 2, True, 0.0, 0.0, False),
        ("peg_insert_4mm", np.pi / 2, True, 0.0, 0.0, True),
        ("rod_insert_12mm", 0.0, False, -0.01, 0.0, True),
        ("rod_insert_12mm", 0.0, False, -0.0005, 0.0, True),
        ("rod_insert_12mm", 0.0, False, 0.002, 0.0, False),
        ("rod_insert_12mm", 0.0, True, 0.0, 0.003, False),
        # Preserve the legacy one-sided depth criterion for either endpoint.
        ("rod_insert_12mm", 0.0, True, -0.05, 0.0, True),
        # Unknown assets retain the legacy yaw-insensitive semantics.
        ("usba", 0.73, False, 0.0, 0.0, True),
    ],
)
def test_factory_symmetry_insertion_reward_and_termination(name, yaw, flipped, z, xy, expected) -> None:
    from isaaclab_tasks.contrib.nist.factory_symmetry_env_cfg import FactorySymmetryEnvCfg
    from isaaclab_tasks.contrib.nist.mdp.rewards import success_reward
    from isaaclab_tasks.contrib.nist.mdp.symmetry import symmetry_progress_context
    from isaaclab_tasks.contrib.nist.mdp.terminations import success_termination, variant_progress_context

    rotation = math_utils.quat_from_euler_xyz(
        torch.tensor([np.pi if flipped else 0.0]), torch.zeros(1), torch.tensor([yaw])
    )
    position = torch.tensor([[xy, 0.0, z + (0.05 if flipped else 0.0)]])
    held = _MeshAsset(torch.tensor([ASSEMBLY_VARIANT_NAMES.index(name)]))
    fixed = object()
    context = SimpleNamespace(
        apply=lambda key, asset: (position, rotation)
        if key == "held_align"
        else (torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
    )
    env = SimpleNamespace(
        scene={"held_asset": held, "fixed_asset": fixed},
        num_envs=1,
        device="cpu",
        extras={},
        event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=context)),
    )
    cfg = FactorySymmetryEnvCfg().terminations.progress_context
    progress = symmetry_progress_context(cfg, env)
    env.termination_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=progress))
    progress(env, **cfg.params)
    assert bool(success_termination(env)) == expected
    assert float(success_reward(env)) == float(expected)
    assert bool(env.extras["successes"]) == expected
    assert FactoryVariantEnvCfg().terminations.progress_context.func is variant_progress_context


@pytest.mark.parametrize("order", [20, 40, 60])
def test_factory_symmetry_masked_point_orbits(order: int) -> None:
    from isaaclab_tasks.contrib.nist.config.agents.models import PointSetEncoder
    from isaaclab_tasks.contrib.nist.symmetry import (
        FactorySymmetry,
        symmetry_complete_points_masked,
        symmetry_rotations,
    )

    torch.manual_seed(19)
    spec = FactorySymmetry(center=(0.02, 0.0, 0.015), axial_order=order)
    points, mask = symmetry_complete_points_masked(torch.randn(256, 3), spec)
    assert int(mask.sum()) == 240
    center = points.new_tensor(spec.center)
    rotated = (points - center) @ symmetry_rotations(spec)[1].T + center
    valid = points[mask]
    assert torch.cdist(valid, rotated[mask], compute_mode="donot_use_mm_for_euclid_dist").amin(-1).max() < 2e-6
    encoder = PointSetEncoder((768, 4), 8)
    cloud = torch.cat((points, mask[:, None]), -1).repeat(3, 1)[None]
    expected = encoder(cloud)
    changed = cloud.clone()
    changed[..., :3] = torch.where(changed[..., 3:] > 0, changed[..., :3], 1e6)
    changed = torch.cat([group[:, torch.randperm(256)] for group in changed.split(256, dim=1)], dim=1)
    torch.testing.assert_close(encoder(changed), expected)
    encoder(cloud).square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())
    with pytest.raises(ValueError, match="at least"):
        symmetry_complete_points_masked(torch.zeros(order - 1, 3), spec)


def test_factory_symmetry_masked_points_preserve_legacy_and_empty_groups() -> None:
    from isaaclab_tasks.contrib.nist.config.agents.models import PointSetEncoder
    from isaaclab_tasks.contrib.nist.symmetry import (
        factory_symmetry,
        symmetry_complete_points,
        symmetry_complete_points_masked,
    )

    seeds = torch.randn(256, 3)
    spec = factory_symmetry("rod_insert_12mm")
    points, mask = symmetry_complete_points_masked(seeds, spec)
    torch.testing.assert_close(points, symmetry_complete_points(seeds, spec))
    assert mask.all()
    legacy = PointSetEncoder((768, 3), 8)
    masked = PointSetEncoder((768, 4), 8)
    masked.load_state_dict(legacy.state_dict())
    cloud = points.repeat(3, 1)[None]
    torch.testing.assert_close(legacy(cloud), masked(torch.cat((cloud, torch.ones_like(cloud[..., :1])), -1)))
    empty = torch.zeros(1, 768, 4)
    assert torch.isfinite(masked(empty)).all()


@pytest.mark.parametrize(
    "size,order,shaft_x", [("small", 20, 0.05075), ("medium", 40, 0.02025), ("large", 60, -0.03025)]
)
def test_factory_symmetry_gears_are_opt_in_rotation_only(size: str, order: int, shaft_x: float) -> None:
    from isaaclab_tasks.contrib.nist.config.agents.models import SymmetryPoseEncoder
    from isaaclab_tasks.contrib.nist.factory_symmetry_env_cfg import FactorySymmetryEnvCfg
    from isaaclab_tasks.contrib.nist.symmetry import factory_symmetry, symmetry_pose_candidates, symmetry_rotations

    name = f"gear_mesh_{size}"
    assert factory_symmetry(name).axial_order == 1
    spec = factory_symmetry(name, gear_symmetry=True)
    assert spec.axial_order == order
    assert not spec.reversible
    assert not spec.insertion_success  # Shaft seating has no tooth-phase requirement.
    assert spec.center[0] == shaft_x
    cfg = FactorySymmetryEnvCfg(gear_symmetry=True)
    assert cfg.observations.perception.scene_point_cloud.params["include_validity"]
    assert cfg.observations.perception.scene_point_cloud.params["gear_symmetry"]
    assert cfg.observations.alignment.pose.params["gear_symmetry"]
    rotations = symmetry_rotations(spec)
    center = torch.tensor([spec.center])
    mask = torch.ones(1, order)
    position = torch.zeros(1, 3)
    original = symmetry_pose_candidates(position, torch.eye(3)[None], center, rotations[None], mask)
    rotation = rotations[1:2]
    position = center - (rotation @ center[..., None]).squeeze(-1)
    changed = symmetry_pose_candidates(position, rotation, center, rotations[None], mask)
    encoder = SymmetryPoseEncoder((order, 10), 8)
    torch.testing.assert_close(encoder(original), encoder(changed), atol=1e-6, rtol=1e-5)


def test_factory_symmetry_success_support_is_independent_of_flip(monkeypatch) -> None:
    import isaaclab_tasks.contrib.nist.mdp.symmetry as symmetry_mdp
    from isaaclab_tasks.contrib.nist.symmetry import FactorySymmetry, factory_symmetry

    # A validated rotation-only contract must use full yaw error, unlike legacy USB-A.
    def metadata(name, rod_axial_samples=8):
        if name == "usba":
            return FactorySymmetry(axial_order=2, insertion_success=True)
        return factory_symmetry(name, rod_axial_samples)

    monkeypatch.setattr(symmetry_mdp, "factory_symmetry", metadata)
    test_factory_symmetry_insertion_reward_and_termination("usba", np.pi, False, 0.0, 0.0, True)
    test_factory_symmetry_insertion_reward_and_termination("usba", np.pi / 2, False, 0.0, 0.0, False)


@pytest.mark.parametrize(
    "size", [int(v.name.rsplit("m", 1)[1]) for v in ASSEMBLY_VARIANTS if v.name.startswith("nut_thread")]
)
@pytest.mark.parametrize("target", ["bolt_head", "legacy_depth"])
def test_factory_nut_seating_faces_bounds_and_immediate_success(size, target) -> None:
    from isaaclab_tasks.contrib.nist.factory_symmetry_env_cfg import FactorySymmetryEnvCfg
    from isaaclab_tasks.contrib.nist.mdp.rewards import success_reward
    from isaaclab_tasks.contrib.nist.mdp.symmetry import symmetry_progress_context
    from isaaclab_tasks.contrib.nist.mdp.terminations import success_termination

    # Independently measured face planes and existing task alignment offsets [m].
    lower, upper, head, old_bottom, old_target = {
        4: (0.004810, 0.008017, 0.004, 0.0048, 0.01318),
        8: (0.009338, 0.015842, 0.008, 0.0093, 0.018),
        12: (0.012987, 0.023012, 0.012, 0.013, 0.0218),
        16: (0.012656, 0.025656, 0.010, 0.010, 0.022),
    }[size]
    plane = head if target == "bolt_head" else old_target + lower - old_bottom
    position = torch.tensor([[0.0, 0.0, plane - lower + 0.0002], [0.0, 0.0, plane + upper + 0.0002]])
    quat = math_utils.quat_from_euler_xyz(torch.tensor([0.0, np.pi]), torch.zeros(2), torch.tensor([0.73, 2.19]))
    held = _MeshAsset(torch.full((2,), ASSEMBLY_VARIANT_NAMES.index(f"nut_thread_m{size}")))
    held.data = SimpleNamespace(
        root_pos_w=wp.from_torch(position, dtype=wp.vec3), root_quat_w=wp.from_torch(quat, dtype=wp.quat)
    )
    fixed = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=wp.zeros(2, dtype=wp.vec3, device="cpu"),
            root_quat_w=wp.from_torch(torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1), dtype=wp.quat),
        )
    )
    context = SimpleNamespace(
        apply=lambda key, asset: (
            (position + math_utils.quat_apply(quat, torch.tensor([[0.0, 0.0, old_bottom]]).repeat(2, 1)), quat)
            if key == "held_align"
            else (
                torch.tensor([[0.0, 0.0, old_target]]).repeat(2, 1),
                torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1),
            )
        )
    )
    env = SimpleNamespace(
        scene={"held_asset": held, "fixed_asset": fixed},
        num_envs=2,
        device="cpu",
        step_dt=0.02,
        extras={},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    cfg = FactorySymmetryEnvCfg().terminations.progress_context
    cfg.params.update(nut_seating_target=target)
    progress = symmetry_progress_context(cfg, env)
    env.termination_manager = SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=progress))

    def tick():
        progress(env, **cfg.params)
        torch.testing.assert_close(success_reward(env).bool(), success_termination(env))
        torch.testing.assert_close(env.extras["successes"], progress.is_success)
        return progress.is_success.clone()

    assert tick().all()
    # Invalid geometry clears success immediately; returning to the target restores it.
    for delta, dx, tilt in [(0.002, 0.0, 0.0), (-0.002, 0.0, 0.0), (0.0, 0.002, 0.0), (0.0, 0.0, 0.1)]:
        saved_pos, saved_quat = position.clone(), quat.clone()
        position[:, 2] += delta
        position[:, 0] += dx
        if tilt:
            quat[:] = math_utils.quat_from_euler_xyz(torch.tensor([tilt, np.pi + tilt]), torch.zeros(2), torch.zeros(2))
        assert not tick().any()
        position.copy_(saved_pos)
        quat.copy_(saved_quat)
        assert tick().all()


@pytest.mark.parametrize(
    "size", [int(v.name.rsplit("m", 1)[1]) for v in ASSEMBLY_VARIANTS if v.name.startswith("nut_thread")]
)
def test_factory_nut_observation_flip_preserves_phase_and_legacy(size: int) -> None:
    from isaaclab_tasks.contrib.nist.config.agents.models import PointSetEncoder, SymmetryPoseEncoder
    from isaaclab_tasks.contrib.nist.symmetry import (
        factory_symmetry,
        symmetry_complete_points,
        symmetry_pose_candidates,
        symmetry_rotations,
    )

    name = f"nut_thread_m{size}"
    legacy = factory_symmetry(name)
    identity = factory_symmetry(name, nut_symmetry="identity")
    flipped = factory_symmetry(name, nut_symmetry="flip")
    assert legacy.center == (0.0, 0.0, 0.0) and not legacy.reversible
    assert identity.center == flipped.center
    assert not identity.reversible and flipped.reversible
    assert not flipped.insertion_success
    group = symmetry_rotations(flipped)
    assert len(group) == 2
    torch.testing.assert_close(group[1] @ group[1], torch.eye(3))
    assert torch.linalg.det(group[1]) > 0.99999
    center = torch.tensor(flipped.center)
    position = center - (group @ center)
    candidates = symmetry_pose_candidates(
        position, group, center.expand(2, -1), group.expand(2, -1, -1, -1), torch.ones(2, 2)
    )
    encoder = SymmetryPoseEncoder((2, 10), 8)
    torch.testing.assert_close(encoder(candidates)[0], encoder(candidates)[1], atol=1e-6, rtol=1e-5)
    points = symmetry_complete_points(torch.randn(256, 3) * 0.01, flipped)
    moved = (points - center) @ group[1].T + center
    cloud = torch.stack([points, moved]).repeat(1, 3, 1)
    point_encoder = PointSetEncoder((768, 3), 8)
    torch.testing.assert_close(point_encoder(cloud)[0], point_encoder(cloud)[1], atol=1e-6, rtol=1e-5)
    # Face pooling must not erase arbitrary thread yaw as sixfold pooling would.
    yaw = math_utils.matrix_from_quat(
        math_utils.quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), torch.tensor([np.pi / 3]))
    )
    assert not torch.isclose(yaw[:, None], group[None], atol=1e-5).all(dim=-1).all(dim=-1).any()


def test_factory_nut_reset_flip_preserves_center_and_other_assets() -> None:
    from isaaclab_tasks.contrib.nist.symmetry import factory_symmetry

    context, fixed, held = _variant_context()
    n = len(ASSEMBLY_VARIANTS)
    fixed.data = SimpleNamespace(
        root_pos_w=wp.zeros(n, dtype=wp.vec3, device="cpu"),
        root_quat_w=wp.from_torch(torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1), dtype=wp.quat),
    )
    held.data = SimpleNamespace(default_root_state=wp.zeros((n, 13), dtype=float, device="cpu"))
    outputs = []
    held.write_root_pose_to_sim = lambda pose, env_ids: outputs.append(pose.clone())
    held.write_root_com_velocity_to_sim = lambda vel, env_ids: None
    env = SimpleNamespace(
        device="cpu",
        scene={"held_asset": held, "fixed_asset": fixed},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    for flip in (False, True):
        torch.manual_seed(59)
        factory_events.reset_variant_held_asset_on_fixed_asset(
            env,
            torch.arange(n),
            (0.7, 0.7),
            SceneEntityCfg("fixed_asset"),
            SceneEntityCfg("held_asset"),
            nut_face_flip=flip,
        )
    normal, flipped = outputs
    for i, name in enumerate(ASSEMBLY_VARIANT_NAMES):
        if not name.startswith("nut_thread_"):
            torch.testing.assert_close(normal[i], flipped[i])
            continue
        center = torch.tensor(factory_symmetry(name, nut_symmetry="flip").center)[None]
        before = normal[i : i + 1, :3] + math_utils.quat_apply(normal[i : i + 1, 3:], center)
        after = flipped[i : i + 1, :3] + math_utils.quat_apply(flipped[i : i + 1, 3:], center)
        torch.testing.assert_close(before, after)
        axis = torch.tensor([[0.0, 0.0, 1.0]])
        torch.testing.assert_close(
            math_utils.quat_apply(normal[i : i + 1, 3:], axis), -math_utils.quat_apply(flipped[i : i + 1, 3:], axis)
        )


def test_joint_action_mixture_matches_reference_likelihood_and_gradient() -> None:
    """Fit one joint distribution, with a one-mode unit-variance MSE limit."""
    from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal

    from isaaclab_tasks.contrib.nist.config.agents.mixture_distillation import JointGaussianMixture

    torch.manual_seed(5)
    raw = torch.randn(6, 3 * 9, requires_grad=True)
    target = torch.randn(6, 8)
    mixture = JointGaussianMixture(8, num_modes=3)
    mixture.update(raw)
    reference = MixtureSameFamily(
        Categorical(logits=raw[:, :3]), Independent(Normal(raw[:, 3:].reshape(6, 3, 8), 1.0), 1)
    )
    actual = mixture.log_prob(target)
    torch.testing.assert_close(actual, reference.log_prob(target))
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), raw, retain_graph=True)[0],
        torch.autograd.grad(reference.log_prob(target).sum(), raw)[0],
    )
    single = JointGaussianMixture(8, num_modes=1)
    single.update(raw[:, :9])
    nll = -2 * single.log_prob(target).mean() / 8
    mse = (raw[:, 1:9] - target).square().mean()
    torch.testing.assert_close(torch.autograd.grad(nll, raw, retain_graph=True)[0], torch.autograd.grad(mse, raw)[0])


def test_joint_action_mixture_preserves_modes_and_resets_finished_environments() -> None:
    """Do not average opposing actions, switch every step, or retain finished-episode modes."""
    from isaaclab_tasks.contrib.nist.config.agents.mixture_distillation import JointGaussianMixture

    mixture = JointGaussianMixture(2, num_modes=2, rollout_std=0, mode_hold_steps=3)
    # Two coordinated vectors: their expectation would be zero.
    left = torch.tensor([[2.0, 0.0, -1.0, -2.0, 1.0, 2.0]]).repeat(2, 1)
    right = left.clone()
    right[:, :2] = right[:, :2].flip(-1)
    with torch.no_grad():
        mixture.update(left)
        torch.testing.assert_close(mixture.control_output(), torch.tensor([[-1.0, -2.0]]).repeat(2, 1))
        mixture.reset(torch.tensor([True, False]))
        mixture.update(right)
        result = mixture.control_output()
        torch.testing.assert_close(result, torch.tensor([[1.0, 2.0], [-1.0, -2.0]]))
        mixture.control_output()
        mixture.update(right)
        result = mixture.control_output()
        torch.testing.assert_close(result, torch.tensor([[1.0, 2.0], [1.0, 2.0]]))
    state = mixture._remaining.clone()
    mixture.deterministic_output(left.requires_grad_())
    assert torch.equal(state, mixture._remaining)


def test_mixture_distillation_updates_modes_and_preserves_checkpoint_contract() -> None:
    """Exercise the real storage/optimizer loop, frozen teacher, and rollout-state restoration."""
    from rsl_rl.storage import RolloutStorage

    from isaaclab_tasks.contrib.nist.config.agents.mixture_distillation import (
        MixtureDistillation,
        MixtureSimBaModel,
    )

    torch.manual_seed(9)
    obs = TensorDict({"state": torch.randn(4, 3)}, batch_size=[4])
    groups = {"student": ["state"], "teacher": ["state"]}
    student = MixtureSimBaModel(
        obs,
        groups,
        "student",
        2,
        hidden_dim=16,
        num_blocks=1,
        distribution_cfg={
            "class_name": "isaaclab_tasks.contrib.nist.config.agents.mixture_distillation:JointGaussianMixture",
            "num_modes": 2,
            "mode_hold_steps": 8,
        },
    )
    teacher = SimBaModel(obs, groups, "teacher", 2, hidden_dim=16, num_blocks=1)
    storage = RolloutStorage("distillation", 4, 4, obs, [2], "cpu")
    algorithm = MixtureDistillation(student, teacher, storage, num_learning_epochs=2, gradient_length=2)
    before_student = {k: v.clone() for k, v in student.state_dict().items()}
    before_teacher = {k: v.clone() for k, v in teacher.state_dict().items()}
    with torch.no_grad():
        for _ in range(4):
            algorithm.act(obs)
            algorithm.process_env_step(obs, torch.zeros(4), torch.zeros(4, dtype=torch.bool), {})
    mode = student.distribution._active_mode.clone()
    remaining = student.distribution._remaining.clone()
    metrics = algorithm.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert "mixture_nll" in metrics and "behavior" in metrics
    assert torch.equal(mode, student.distribution._active_mode)
    assert torch.equal(remaining, student.distribution._remaining)
    assert any(not torch.equal(before_student[k], v) for k, v in student.state_dict().items())
    assert all(torch.equal(before_teacher[k], v) for k, v in teacher.state_dict().items())
    checkpoint = algorithm.save()
    restored = MixtureSimBaModel(
        obs,
        groups,
        "student",
        2,
        hidden_dim=16,
        num_blocks=1,
        distribution_cfg={
            "class_name": "isaaclab_tasks.contrib.nist.config.agents.mixture_distillation:JointGaussianMixture",
            "num_modes": 2,
            "mode_hold_steps": 8,
        },
    )
    restored.load_state_dict(checkpoint["student_state_dict"], strict=True)
    assert restored.distribution._active_mode is None


@pytest.mark.parametrize("weight", [1.0, 0.5, 0.1, 0.0])
def test_factory_shared_guidance_floor_clamps_the_original_curve(weight: float) -> None:
    """A floor preserves the old curve until it crosses the threshold."""
    algorithm, _ = _shared_decoder_algorithm()
    algorithm.state_rollout_prob_floor = 0.1
    progress = np.arccos(2.0 * weight - 1.0) / np.pi
    duration = algorithm.schedule_end - algorithm.schedule_start
    algorithm.schedule_updates = algorithm.schedule_start + progress * duration
    assert algorithm.state_rollout_prob == pytest.approx(max(0.1, 0.5 * weight))
    assert algorithm.state_rollout_prob / algorithm.state_rollout_prob_initial == pytest.approx(max(0.2, weight))


def test_factory_decision_distribution_masks_only_unavailable_gripper_decisions() -> None:
    """Likelihoods, entropy, KL and gradients use the rollout controller's decision mask."""
    from torch.distributions import Normal, kl_divergence

    from isaaclab_tasks.contrib.nist.config.agents.decision_policy import FactoryDecisionHeteroscedasticDistribution

    distribution = FactoryDecisionHeteroscedasticDistribution(8)
    ready = torch.tensor([[True], [False]])
    held = torch.tensor([[-1.0], [1.0]])
    distribution.set_controller_state(ready, held)
    output = torch.zeros(2, 15, requires_grad=True)
    with torch.no_grad():
        output[:, 7:14] = torch.tensor([-100.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    distribution.update(output)
    samples = distribution.sample()
    assert samples[1, 7] == 1.0
    torch.testing.assert_close(distribution.std[:, :2], torch.tensor([[0.05, 2.0], [0.05, 2.0]]))
    assert distribution.std[1, 7] == 0.0
    old = tuple(value.detach().clone() for value in distribution.params)
    reference = Normal(old[0], old[1])
    mask = torch.cat((torch.ones(2, 7), ready.float()), -1)
    torch.testing.assert_close(distribution.log_prob(samples), (reference.log_prob(samples) * mask).sum(-1))
    torch.testing.assert_close(distribution.entropy, (reference.entropy() * mask).sum(-1))
    (-distribution.log_prob(samples).mean()).backward()
    assert output.grad[1, 14] == 0.0
    assert output.grad[1, :7].abs().sum() > 0.0
    changed = output.detach().clone()
    changed[:, 14] = 2.0
    distribution.update(changed)
    current = distribution.params
    expected = (kl_divergence(reference, Normal(current[0], current[1])) * mask).sum(-1)
    torch.testing.assert_close(distribution.kl_divergence(old, current), expected)
    assert expected[0] > 0.0 and expected[1] == 0.0


@pytest.mark.parametrize("beta", [False, True])
def test_factory_decision_actor_rollout_and_export_preserve_controller_semantics(beta: bool) -> None:
    """PPO minibatches retain readiness, and exported actions use the same caps and held gripper."""
    from isaaclab_tasks.contrib.nist.mdp.decision_control import FACTORY_DECISION_ACTION_CAPS

    algorithm, obs = _shared_decoder_algorithm(decision_aware=True, beta=beta)
    actor = algorithm.actor
    actor(obs, stochastic_output=True)
    torch.testing.assert_close(actor.output_std[:, :7], torch.ones(4, 7))
    torch.testing.assert_close(actor(obs)[:, :7], torch.zeros(4, 7))
    with torch.no_grad():
        projection = next(child for child in reversed(list(actor.mlp.modules())) if isinstance(child, torch.nn.Linear))
        projection.bias[:7].fill_(100.0)
        projection.bias[14] = -0.7
    actor.eval()
    caps = torch.tensor(FACTORY_DECISION_ACTION_CAPS)
    expected = actor(obs).clamp(-caps, caps)
    assert expected[1, 7] == 1.0 and expected[3, 7] == -1.0
    visual = obs.select("proprio", "wrist_depth_1", "wrist_depth_2")
    for exported in (torch.jit.script(actor.as_jit()), actor.as_onnx()):
        torch.testing.assert_close(exported(*visual.values()), expected)
    # The actor's observation path must refresh readiness for shuffled minibatches.
    shuffled = obs[torch.tensor([3, 0, 2, 1])]
    actions = actor(shuffled, stochastic_output=True)
    parameters = tuple(value.detach().clone() for value in actor.output_distribution_params)
    previous_log_prob = actor.get_output_log_prob(actions).detach()
    actor(shuffled, stochastic_output=True)
    torch.testing.assert_close(actor.get_output_log_prob(actions), previous_log_prob)
    torch.testing.assert_close(actor.get_kl_divergence(parameters, actor.output_distribution_params), torch.zeros(4))

    for _ in range(2):
        with torch.no_grad():
            algorithm.act(obs)
            algorithm.process_env_step(obs, torch.arange(4, dtype=torch.float32), torch.zeros(4), {})
    with torch.no_grad():
        algorithm.compute_returns(obs)
    metrics = algorithm.update()
    assert all(np.isfinite(value) for value in metrics.values())


def test_factory_accepted_gripper_switch_and_controller_observation(monkeypatch) -> None:
    """Cooldown requests do not change accepted state or incur a switch cost; reset is per episode."""
    from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
    from isaaclab.managers import RewardTermCfg

    from isaaclab_tasks.contrib.nist.mdp.actions import RateLimitedBinaryJointPositionAction
    from isaaclab_tasks.contrib.nist.mdp.decision_control import FactoryAcceptedGripperSwitch

    action = RateLimitedBinaryJointPositionAction.__new__(RateLimitedBinaryJointPositionAction)
    action._hold_steps = 2.0
    action._steps_since_update = torch.tensor([2.0, 2.0])
    action._held_raw_actions = torch.zeros(2, 1)
    action._raw_actions = torch.zeros(2, 1)
    monkeypatch.setattr(
        BinaryJointPositionAction, "process_actions", lambda self, values: self._raw_actions.copy_(values)
    )
    env = SimpleNamespace(num_envs=2, device="cpu", action_manager=SimpleNamespace(get_term=lambda name: action))
    reward = FactoryAcceptedGripperSwitch(RewardTermCfg(func=FactoryAcceptedGripperSwitch), env)
    torch.testing.assert_close(action.controller_state[:, 1], torch.zeros(2))
    action.process_actions(torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.zeros(2))
    torch.testing.assert_close(action.controller_state[:, 1], torch.full((2,), 0.5))
    action.process_actions(-torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.zeros(2))
    action.process_actions(-torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.ones(2))
    reward.reset([0])
    action._raw_actions.fill_(1.0)
    torch.testing.assert_close(reward(env), torch.tensor([0.0, 1.0]))


def test_factory_shared_environment_caps_before_manager_processing(monkeypatch) -> None:
    """The runner's requested actions remain intact while managers receive capped commands."""
    from isaaclab.envs import ManagerBasedRLEnv

    from isaaclab_tasks.contrib.nist.factory_shared_env import FactorySharedEnv
    from isaaclab_tasks.contrib.nist.mdp.decision_control import FACTORY_DECISION_ACTION_CAPS

    env = FactorySharedEnv.__new__(FactorySharedEnv)
    env._factory_action_caps = torch.tensor(FACTORY_DECISION_ACTION_CAPS)
    monkeypatch.setattr(ManagerBasedRLEnv, "step", lambda self, action: action)
    requested = torch.full((2, 8), 100.0)
    executed = env.step(requested)
    torch.testing.assert_close(executed, env._factory_action_caps.expand_as(requested))
    torch.testing.assert_close(requested, torch.full_like(requested, 100.0))


@pytest.mark.parametrize("recipe", ["Symmetry", "Decision"])
def test_factory_shared_experiment_recipes_are_registered_and_opt_in(recipe: str) -> None:
    """Both source-controlled recipes resolve without changing the existing Factory defaults."""
    from isaaclab_tasks.contrib.nist.factory_shared_env_cfg import FACTORY_SHARED_RESET_PHASES
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    task = f"IsaacContrib-Factory-Shared-{recipe}-Franka"
    cfg = resolve_presets(load_cfg_from_registry(task, "env_cfg_entry_point"), selected=["newton_mjwarp"])
    cfg.validate()
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    reset = cfg.events.reset_strategies.params
    assert tuple(reset["reset_term"].params["terms"]["reset_strategies"].params["terms"]) == FACTORY_SHARED_RESET_PHASES
    assert cfg.actions.gripper_action.control_hz == 1.0
    assert cfg.scene.wrist_camera_1.width == cfg.scene.wrist_camera_2.width == 128
    assert agent.algorithm.num_mini_batches == 16
    assert agent.algorithm.alignment_decay == (recipe == "Symmetry")
    assert reset["uniform_cell_mix"] == (0.0 if recipe == "Symmetry" else 0.2)
    if recipe == "Decision":
        assert cfg.observations.policy.gripper_controller is not None
        assert cfg.observations.proprio.gripper_controller is not None
        assert cfg.rewards.gripper_switch.weight == -4.0e-4
        assert agent.algorithm.state_rollout_prob_floor == 0.1
        assert cfg.action_caps is not None
    assert FactorySharedDecoderPPORunnerCfg().algorithm.state_rollout_prob_floor is None
    baseline = resolve_presets(FactoryDepthEnvCfg(), selected=["newton_mjwarp"])
    assert baseline.actions.gripper_action.control_hz == float("inf")


def test_factory_shared_bank_selection_checks_hash_and_preserves_rank_mapping(tmp_path) -> None:
    """Four ranks share a source bank, with early rejection of a modified artifact."""
    import hashlib
    import json

    from isaaclab_tasks.contrib.nist.factory_shared_env import configure_factory_shared_bank
    from isaaclab_tasks.contrib.nist.factory_shared_env_cfg import FactorySharedDecisionEnvCfg

    cfg = FactorySharedDecisionEnvCfg()
    cfg.reset_bank_root = str(tmp_path)
    directory = tmp_path / "rank_01"
    directory.mkdir()
    source = directory / "flip_train_bank.pt"
    source.write_bytes(b"test bank content")
    (directory / "flip_manifest.json").write_text(
        json.dumps(
            {
                "train": {"count": 140, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
            }
        )
    )
    configure_factory_shared_bank(cfg, rank=7)
    assert cfg.events.reset_strategies.params["reset_bank_path"] == str(source)
    assert cfg.events.reset_strategies.params["state_table_size"] == 140
    source.write_bytes(b"changed bank content")
    with pytest.raises(ValueError, match="checksum"):
        configure_factory_shared_bank(cfg, rank=4)


def test_factory_decision_beta_matches_transformed_likelihoods_and_cooldown_masking() -> None:
    """Beta likelihoods include the scale Jacobian, while ignored gripper requests have no effect."""
    from torch.distributions import AffineTransform, Beta, Normal, TransformedDistribution, kl_divergence

    from isaaclab_tasks.contrib.nist.config.agents.decision_policy import FactoryDecisionBetaDistribution
    from isaaclab_tasks.contrib.nist.mdp.decision_control import FACTORY_DECISION_ACTION_CAPS

    distribution = FactoryDecisionBetaDistribution(8)
    ready = torch.tensor([[True], [False], [True]])
    held = torch.tensor([[1.0], [-1.0], [1.0]])
    distribution.set_controller_state(ready, held)
    output = torch.randn(3, 15, requires_grad=True)
    distribution.update(output)
    old = tuple(value.detach().clone() for value in distribution.params)
    caps = torch.tensor(FACTORY_DECISION_ACTION_CAPS[:7])
    reference_arm = TransformedDistribution(Beta(old[0], old[1]), [AffineTransform(-caps, 2.0 * caps)])
    reference_gripper = Normal(old[2], old[3])
    actions = distribution.sample()
    assert (actions[:, :7].abs() <= caps).all()
    assert actions[1, 7] == -1.0
    torch.testing.assert_close(
        distribution.log_prob(actions),
        reference_arm.log_prob(actions[:, :7]).sum(-1) + (reference_gripper.log_prob(actions[:, 7:]) * ready).sum(-1),
    )
    torch.testing.assert_close(
        distribution.entropy,
        (Beta(old[0], old[1]).entropy() + (2.0 * caps).log()).sum(-1) + (reference_gripper.entropy() * ready).sum(-1),
    )
    boundary = torch.cat((caps.expand(3, -1), held), -1)
    assert torch.isfinite(distribution.log_prob(boundary)).all()
    (-distribution.log_prob(actions).mean()).backward()
    assert torch.isfinite(output.grad).all()
    assert output.grad[1, 14] == 0.0
    assert output.grad[1, :14].abs().sum() > 0.0
    changed = output.detach().clone()
    changed[:, 14] += 1.0
    distribution.update(changed)
    current = distribution.params
    expected_kl = kl_divergence(Beta(old[0], old[1]), Beta(current[0], current[1])).sum(-1) + (
        kl_divergence(reference_gripper, Normal(current[2], current[3])) * ready
    ).sum(-1)
    torch.testing.assert_close(distribution.kl_divergence(old, current), expected_kl)
    assert expected_kl[0] > 0.0 and expected_kl[1] == 0.0


@pytest.mark.parametrize("preset,end,final", [("early_handoff", 15000, 0.0), ("supervision_floor", 35000, 0.1)])
def test_factory_four_asset_beta_presets_match_historical_guidance(preset: str, end: int, final: float) -> None:
    """The two four-asset treatments vary the cosine end point without a clamped floor."""
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab_tasks.utils.preset_cli import enumerate_task_presets
    from isaaclab_tasks.utils.preset_target import PresetTarget

    task = "IsaacContrib-Factory-Shared-FourAsset-Beta-Franka"
    assert {"early_handoff", "supervision_floor"} <= set(enumerate_task_presets(task)[PresetTarget.DOMAIN])
    cfg = resolve_presets(load_cfg_from_registry(task, "env_cfg_entry_point"), selected=["newton_mjwarp"])
    cfg.validate()
    agent = resolve_presets(load_cfg_from_registry(task, "rsl_rl_cfg_entry_point"), selected=[preset])
    assert cfg.events.assembly_variants.params["variant_names"] == [
        "rod_insert_12mm",
        "rod_insert_16mm",
        "peg_insert_12mm",
        "peg_insert_16mm",
    ]
    assert cfg.events.reset_strategies.params["uniform_cell_mix"] == 0.2
    assert cfg.reset_bank_ranks_per_file == 1
    assert cfg.reset_bank_filename == "train_bank.pt" and cfg.reset_bank_manifest == "manifest.json"
    assert agent.max_iterations == 50000 and agent.seed == 42
    assert agent.algorithm.num_mini_batches == 16 and agent.algorithm.num_learning_epochs == 5
    assert agent.num_steps_per_env == 32
    assert agent.actor.distribution_cfg.class_name.endswith(":FactoryDecisionBetaDistribution")
    assert agent.algorithm.schedule_start == 5000 and agent.algorithm.schedule_end == end
    assert agent.algorithm.state_rollout_prob_final == final
    assert agent.algorithm.state_rollout_prob_floor is None
    assert not agent.algorithm.alignment_decay and agent.algorithm.alignment_coef == 0.1
    algorithm, _ = _shared_decoder_algorithm(decision_aware=True, beta=True)
    algorithm.schedule_start = agent.algorithm.schedule_start
    algorithm.schedule_end = agent.algorithm.schedule_end
    algorithm.state_rollout_prob_final = agent.algorithm.state_rollout_prob_final
    algorithm.state_rollout_prob_floor = agent.algorithm.state_rollout_prob_floor
    for step in (0, 5000, 10000, 15000, 25000, 35000, 50000):
        progress = np.clip((step - 5000) / (end - 5000), 0.0, 1.0)
        weight = (1.0 + np.cos(np.pi * progress)) / 2.0
        algorithm.schedule_updates = step
        assert algorithm.state_rollout_prob == pytest.approx(final + (0.5 - final) * weight)
        assert algorithm.state_rollout_prob / 0.5 == pytest.approx(2.0 * final + (1.0 - 2.0 * final) * weight)


def test_factory_four_asset_banks_use_one_file_per_rank(tmp_path) -> None:
    """Four-asset manifests and filenames differ from the full-NIST augmentation layout."""
    import hashlib
    import json

    from isaaclab_tasks.contrib.nist.factory_shared_env import configure_factory_shared_bank
    from isaaclab_tasks.contrib.nist.factory_shared_env_cfg import FactorySharedFourAssetBetaEnvCfg

    cfg = FactorySharedFourAssetBetaEnvCfg()
    cfg.reset_bank_root = str(tmp_path)
    directory = tmp_path / "rank_07"
    directory.mkdir()
    source = directory / "train_bank.pt"
    source.write_bytes(b"four-asset endpoint bank")
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "endpoint_pairing": "center_flip",
                "train": {"count": 65520, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
            }
        )
    )
    configure_factory_shared_bank(cfg, rank=7)
    assert cfg.events.reset_strategies.params["reset_bank_path"] == str(source)
    assert cfg.events.reset_strategies.params["state_table_size"] == 65520


@pytest.mark.parametrize("recipe", ["Beta", "Heteroscedastic"])
def test_factory_state_recipes_preserve_historical_control_and_bank_contracts(recipe: str, tmp_path) -> None:
    """State recipes have no visual inputs and keep their distinct bank and nut-success contracts."""
    import hashlib
    import json

    from isaaclab_tasks.contrib.nist.factory_shared_env import configure_factory_shared_bank
    from isaaclab_tasks.contrib.nist.factory_shared_env_cfg import FACTORY_SHARED_RESET_PHASES
    from isaaclab_tasks.utils import load_cfg_from_registry, resolve_presets

    task = f"IsaacContrib-Factory-State-{recipe}-Franka"
    cfg = resolve_presets(load_cfg_from_registry(task, "env_cfg_entry_point"))
    cfg.validate()
    agent = resolve_presets(load_cfg_from_registry(task, "rsl_rl_cfg_entry_point"))
    assert cfg.scene.wrist_camera_1 is None and cfg.scene.wrist_camera_2 is None
    assert set(vars(cfg.observations)) == {"policy", "perception"}
    assert list(vars(cfg.observations.policy))[-2:] == ["joint_velocity_ratio", "gripper_controller"]
    assert cfg.observations.perception.scene_point_cloud.params["held_num_points"] == 256
    reset = cfg.events.reset_strategies.params
    assert tuple(reset["reset_term"].params["terms"]["reset_strategies"].params["terms"]) == FACTORY_SHARED_RESET_PHASES
    assert len(cfg.events.assembly_variants.params["variant_names"]) == len(DEFAULT_ASSEMBLY_VARIANT_NAMES)
    assert reset["uniform_cell_mix"] == 0.2
    assert cfg.actions.gripper_action.control_hz == 1.0
    assert cfg.rewards.gripper_switch.weight == -4.0e-4
    expected_target = None if recipe == "Beta" else "legacy_depth"
    assert cfg.terminations.progress_context.params["nut_seating_target"] == expected_target
    assert agent.obs_groups == {"actor": ["policy", "perception"], "critic": ["policy", "perception"]}
    assert agent.algorithm.class_name == "PPO"
    assert agent.algorithm.num_mini_batches == 4 and agent.algorithm.num_learning_epochs == 5
    assert agent.max_iterations == 50000 and agent.seed == 42 and agent.num_steps_per_env == 32
    assert agent.actor.distribution_cfg.class_name.endswith(f":FactoryDecision{recipe}Distribution")
    assert cfg.reset_bank_ranks_per_file == 1
    cfg.reset_bank_root = str(tmp_path)
    directory = tmp_path / "rank_07"
    directory.mkdir()
    bank_name = "train_bank.pt" if recipe == "Beta" else "flip_train_bank.pt"
    manifest_name = "manifest.json" if recipe == "Beta" else "flip_manifest.json"
    source = directory / bank_name
    source.write_bytes(b"rank-specific reset states")
    (directory / manifest_name).write_text(
        json.dumps({"train": {"count": 28, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}})
    )
    configure_factory_shared_bank(cfg, rank=7)
    assert reset["reset_bank_path"] == str(source) and reset["state_table_size"] == 28


@pytest.mark.parametrize("recipe", ["Beta", "Heteroscedastic"])
def test_factory_state_decision_actor_ppo_and_export(recipe: str) -> None:
    """State-only PPO refreshes raw controller masks through normalization, shuffling and export."""
    from rsl_rl.algorithms import PPO

    from isaaclab_tasks.contrib.nist.mdp.decision_control import FACTORY_DECISION_ACTION_CAPS
    from isaaclab_tasks.utils import load_cfg_from_registry, resolve_presets

    cfg = resolve_presets(
        load_cfg_from_registry(f"IsaacContrib-Factory-State-{recipe}-Franka", "rsl_rl_cfg_entry_point")
    )
    obs = TensorDict({"policy": torch.randn(4, 159), "perception": torch.randn(4, 2304)}, batch_size=[4])
    obs["policy"][:, -2:] = torch.tensor([[0.0, 0.0], [1.0, 0.5], [1.0, 0.0], [0.0, 1.0]])
    for model in (cfg.actor, cfg.critic):
        model.hidden_dim = 16
        model.num_blocks = 1
        model.encoder_cfg = {"perception": SimBaModelCfg.MLPEncoderCfg(hidden_dims=[8], output_dim=8, activation="elu")}
    cfg.num_steps_per_env = 2
    cfg.algorithm.num_learning_epochs = 1
    cfg.algorithm.num_mini_batches = 2
    config = cfg.to_dict()
    config["multi_gpu"] = None
    algorithm = PPO.construct_algorithm(obs, SimpleNamespace(num_envs=4, num_actions=8), config, "cpu")
    actor = algorithm.actor
    actor(obs, stochastic_output=True)
    torch.testing.assert_close(actor.output_std[:, :7], torch.ones(4, 7))
    with torch.no_grad():
        projection = next(child for child in reversed(list(actor.mlp.modules())) if isinstance(child, torch.nn.Linear))
        projection.bias[:7].fill_(100.0)
        projection.bias[14] = -0.7
    actor.eval()
    caps = torch.tensor(FACTORY_DECISION_ACTION_CAPS)
    expected = actor(obs).clamp(-caps, caps)
    assert expected[1, 7] == 1.0 and expected[3, 7] == -1.0
    for exported in (torch.jit.script(actor.as_jit()), actor.as_onnx()):
        torch.testing.assert_close(exported(obs["policy"], obs["perception"]), expected)
    shuffled = obs[torch.tensor([3, 0, 2, 1])]
    actions = actor(shuffled, stochastic_output=True)
    parameters = tuple(value.detach().clone() for value in actor.output_distribution_params)
    torch.testing.assert_close(actions[[0, 3], 7], torch.tensor([-1.0, 1.0]))
    torch.testing.assert_close(parameters[-2].bool(), shuffled["policy"][:, -1:] <= 0.0)
    previous_log_prob = actor.get_output_log_prob(actions).detach()
    actor(shuffled, stochastic_output=True)
    torch.testing.assert_close(actor.get_output_log_prob(actions), previous_log_prob)
    torch.testing.assert_close(actor.get_kl_divergence(parameters, actor.output_distribution_params), torch.zeros(4))
    # Return to moderate actions before checking finite PPO updates.
    with torch.no_grad():
        projection.bias[:7].zero_()
        for _ in range(2):
            algorithm.act(obs)
            algorithm.process_env_step(obs, torch.arange(4, dtype=torch.float32), torch.zeros(4), {})
        algorithm.compute_returns(obs)
    assert all(np.isfinite(value) for value in algorithm.update().values())


def test_mating_observation_minimizes_frame_distance_over_every_asset_symmetry() -> None:
    """Compare every catalog symmetry with independent six-point rigid alignment, including free axial rotation."""
    rng = np.random.default_rng(83)

    def matrix(pose):
        value = np.eye(4)
        value[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        value[:3, 3] = pose[:3]
        return value

    def axial_rotation(origin, axis, angle):
        value = np.eye(4)
        value[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
        value[:3, 3] = origin - value[:3, :3] @ origin
        return value

    variant_ids, queries, groups, free_axes = [], [], [], []
    equivalent_rows = []
    for variant_id, variant in enumerate(ASSEMBLY_VARIANTS):
        group = np.stack([matrix(pose) for pose in variant.insertion_keypoint.offsets_group().numpy()])
        free = next(
            (
                (np.asarray(entry.origin.pos), Rotation.from_quat(entry.origin.quat).apply(axis))
                for entry in variant.insertion_keypoint.offsets
                if isinstance(entry, SymmetryOffsets)
                for axis, angles in entry.axis_angles
                if not angles
            ),
            None,
        )
        groups.append(group)
        free_axes.append(free)
        base = np.eye(4)
        base[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        base[:3, 3] = rng.uniform(-0.025, 0.025, 3)
        equivalent = [base @ candidate @ np.linalg.inv(group[0]) for candidate in group]
        if free is not None:
            equivalent.extend(base @ axial_rotation(*free, angle) for angle in (0.37, 2.1, 4.7))
        first = len(queries)
        equivalent_rows.append(slice(first, first + len(equivalent)))
        random_queries = []
        for _ in range(5):
            query = np.eye(4)
            query[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            query[:3, 3] = rng.uniform(-0.05, 0.05, 3)
            random_queries.append(query)
        queries.extend(equivalent + random_queries)
        variant_ids.extend([variant_id] * (len(equivalent) + len(random_queries)))

    context, fixed, held = _variant_context(ids=torch.tensor(variant_ids, dtype=torch.int32))
    count = len(queries)
    fixed_world = np.repeat(np.eye(4)[None], count, axis=0)
    fixed_world[:, :3, :3] = Rotation.random(count, random_state=rng).as_matrix()
    fixed_world[:, :3, 3] = rng.uniform(-1, 1, (count, 3))
    goals = [matrix(AssemblyProfile(v.profile).assembled_offset.pose) for v in ASSEMBLY_VARIANTS]
    held_world = np.stack([fixed_world[i] @ goals[v] @ queries[i] for i, v in enumerate(variant_ids)])
    for asset, values in ((fixed, fixed_world), (held, held_world)):
        poses = torch.tensor(
            np.concatenate((values[:, :3, 3], Rotation.from_matrix(values[:, :3, :3]).as_quat()), -1),
            dtype=torch.float32,
        )
        asset.data = SimpleNamespace(
            body_link_pose_w=SimpleNamespace(warp=wp.from_torch(poses[:, None], dtype=wp.transformf))
        )
    env = SimpleNamespace(
        num_envs=count,
        device="cpu",
        extras={},
        scene={"fixed_asset": fixed, "held_asset": held},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    cfg = ObservationTermCfg(
        func=target_asset_pose_in_root_asset_frame,
        params={"context": "assembly_variants", "target_asset_cfg": SceneEntityCfg("held_asset")},
    )
    observation = cfg.func(cfg, env)(env, **cfg.params).numpy()

    measured = []
    for row, (variant_id, query) in enumerate(zip(variant_ids, queries)):
        variant = ASSEMBLY_VARIANTS[variant_id]
        anchors = np.concatenate((np.eye(3), -np.eye(3))) * variant.insertion_keypoint.frame_radius
        candidates = []
        for candidate in groups[variant_id]:
            if (free := free_axes[variant_id]) is not None:
                origin, axis = free
                source = anchors @ candidate[:3, :3].T + candidate[:3, 3] - origin
                target = (anchors - query[:3, 3] - query[:3, :3] @ origin) @ query[:3, :3]
                perpendicular = source - np.outer(source @ axis, axis)
                angle = np.arctan2(np.sum(np.cross(axis, source) * target), np.sum(perpendicular * target))
                candidate = axial_rotation(origin, axis, angle) @ candidate
            pose = query @ candidate
            candidates.append(anchors @ pose[:3, :3].T + pose[:3, 3])
        candidates = np.stack(candidates)
        expected_costs = np.square(candidates - anchors).sum(-1).mean(-1)
        tip = matrix(variant.fixed_tip.pose)
        observed = np.linalg.inv(goals[variant_id]) @ tip @ matrix(observation[row])
        points = anchors @ observed[:3, :3].T + observed[:3, 3]
        cost = np.square(points - anchors).sum(-1).mean()
        np.testing.assert_allclose(cost, expected_costs.min(), rtol=3e-5, atol=3e-9, err_msg=variant.name)
        assert np.square(candidates - points).sum(-1).mean(-1).min() < 3e-10, variant.name
        measured.append(cost)
    for rows in equivalent_rows:
        np.testing.assert_allclose(
            measured[rows], np.full(rows.stop - rows.start, measured[rows.start]), rtol=3e-5, atol=3e-9
        )


@pytest.mark.parametrize("distance_tolerance", [None, 0.002])
def test_success_tolerance_ablation_preserves_orientation_and_asset_rules(monkeypatch, distance_tolerance) -> None:
    """Use a true 3D radius while retaining symmetry-derived orientation and legacy defaults."""
    import isaaclab_tasks.contrib.nist.mdp.terminations as terminations

    count = len(ASSEMBLY_VARIANTS)
    positions = torch.zeros(count, 3)
    angles = torch.zeros(count)
    variants = SimpleNamespace(variant_ids=torch.arange(count), insertion_errors=lambda: (positions, angles))
    monkeypatch.setattr(terminations, "assembly_variant_context", lambda *args: variants)
    cfg = SimpleNamespace(
        params={
            "success_threshold": 0.001,
            "held_asset_cfg": SceneEntityCfg("held"),
            "fixed_asset_cfg": SceneEntityCfg("fixed"),
            "position_tolerance": distance_tolerance,
        }
    )
    env = SimpleNamespace(device="cpu", num_envs=count, scene={"held": None, "fixed": None}, extras={})
    progress = terminations.asset_symmetry_progress_context(cfg, env)
    nuts = torch.tensor([v.seating_face_height is not None for v in ASSEMBLY_VARIANTS])
    all_pass = torch.ones(count, dtype=torch.bool)
    all_fail = ~all_pass
    radial = distance_tolerance is not None
    for x, y, z, angle, expected in (
        (0.00049, 0.0, 0.00099, 0.024, all_pass),
        (0.00199, 0.0, 0.0, 0.0, all_pass if radial else ~nuts),
        (0.0, 0.0, 0.00199, 0.0, all_pass if radial else all_fail),
        (0.0, 0.0, -0.00199, 0.0, all_pass if radial else ~nuts),
        (0.0, 0.0, -0.01, 0.0, all_fail if radial else ~nuts),
        (0.00201, 0.0, 0.0, 0.0, all_fail if radial else ~nuts),
        (0.0019, 0.0, 0.0009, 0.0, all_fail if radial else ~nuts),
        (0.0012, 0.0012, 0.0012, 0.0, all_fail),
        (0.0, 0.0, 0.0, 0.026, all_fail),
    ):
        positions[:] = torch.tensor([x, y, z])
        angles.fill_(angle)
        progress(env, **{key: value for key, value in cfg.params.items() if key != "position_tolerance"})
        torch.testing.assert_close(progress.is_success, expected)
        torch.testing.assert_close(env.extras["successes"], expected)


def test_current_asset_success_at_every_declared_equivalent_pose() -> None:
    """All 19 mating geometries accept their assembled symmetries and reject a 10 mm displacement."""
    from isaaclab_tasks.contrib.nist.mdp.terminations import asset_symmetry_progress_context

    ids, poses = [], []
    for variant_id, variant in enumerate(ASSEMBLY_VARIANTS):
        goal = AssemblyProfile(variant.profile).assembled_offset
        goal_matrix = np.eye(4)
        goal_matrix[:3, :3] = Rotation.from_quat(goal.quat).as_matrix()
        goal_matrix[:3, 3] = goal.pos
        seating = np.eye(4)
        if variant.seating_face_height is not None:
            seating[2, 3] = variant.seating_face_height - variant.held_align.pos[2]
        for candidate in variant.insertion_keypoint.offsets_group().numpy():
            frame = np.eye(4)
            frame[:3, :3] = Rotation.from_quat(candidate[3:]).as_matrix()
            frame[:3, 3] = candidate[:3]
            pose = goal_matrix @ seating @ np.linalg.inv(frame)
            poses.append(np.concatenate((pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())))
            ids.append(variant_id)
    context, fixed, held = _variant_context(ids=torch.tensor(ids, dtype=torch.int32))
    held_pose = torch.tensor(np.asarray(poses), dtype=torch.float32)
    fixed_pose = torch.zeros_like(held_pose)
    fixed_pose[:, 6] = 1.0
    for asset, pose in ((fixed, fixed_pose), (held, held_pose)):
        asset.data = SimpleNamespace(
            body_link_pose_w=SimpleNamespace(warp=wp.from_torch(pose[:, None], dtype=wp.transformf))
        )
    env = SimpleNamespace(
        device="cpu",
        num_envs=len(ids),
        extras={},
        scene={"held_asset": held, "fixed_asset": fixed},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    cfg = SimpleNamespace(
        params={
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "success_threshold": 0.001,
            "position_tolerance": 0.002,
        }
    )
    progress = asset_symmetry_progress_context(cfg, env)
    progress(env, **cfg.params)
    assert progress.is_success.all(), [
        ASSEMBLY_VARIANTS[ids[i]].name for i in (~progress.is_success).nonzero().flatten()
    ]
    held_pose[:, 0] += 0.01
    progress(env, **cfg.params)
    assert not progress.is_success.any()
