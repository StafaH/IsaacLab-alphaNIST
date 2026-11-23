# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visual actor temporal behavior, teacher isolation and multi-task fixation."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

pytest.importorskip("isaaceye", reason="Foveated AlphaNIST tests require the alphanist extra")

from isaaceye.learning.fusion import LanguageVisionFusion

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import instantiate
from isaaclab.utils.math import quat_apply

from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from isaaclab_tasks.contrib.nist.config.agents.depth_models import SpatialSoftmax2d
from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
from isaaclab_tasks.contrib.nist.config.agents.visual_models import VisionFusion, VisualRecurrentModel
from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import FactoryFoveatedEnvCfg
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import AssemblyVariantContext
from isaaclab_tasks.contrib.nist.mdp.depth import preprocess_factory_depth
from isaaclab_tasks.contrib.nist.mdp.vision import goal_gaze_angles
from isaaclab_tasks.utils import resolve_presets
from isaaclab_tasks.utils import resolve_task_config


@pytest.mark.parametrize("uniform,std_output", [(False, None), (True, None), (True, -20.0), (True, 20.0)])
def test_ppo_adapter_matches_pinned_ppo_when_oracle_weight_is_zero(uniform, std_output):
    """Extraction must preserve the motor optimizer and normalization behavior."""
    import copy

    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel

    from isaaclab_tasks.contrib.nist.config.agents.ppo import NistOraclePPO, NistVisualPPO
    from isaaclab_tasks.contrib.nist.config.agents.storage import RecurrentRolloutStorage

    torch.manual_seed(43)
    obs = _observations(4)
    if not uniform:
        obs["oracle"] = torch.tensor([[0.2, -0.1, 1.0]]).expand(4, -1).clone()
    distribution = {"class_name": "GaussianDistribution", "init_std": 0.3}
    if std_output is not None:
        from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_visual_cfg import FactoryVisualPPORunnerCfg

        cfg = resolve_presets(FactoryVisualPPORunnerCfg(), selected=("state_dependent_std",))
        distribution = cfg.actor.distribution_cfg.to_dict()
    actor = _model(obs, distribution_cfg=distribution)
    if std_output is not None:
        projection = next(layer for layer in reversed(list(actor.mlp.modules())) if isinstance(layer, torch.nn.Linear))
        with torch.no_grad():
            projection.weight.zero_()
            projection.bias.zero_()
            actor.distribution.init_mlp_weights(actor.mlp)
    critic = MLPModel(obs, {"critic": ["proprio"]}, "critic", 1, hidden_dims=[16], obs_normalization=True)
    storage = RecurrentRolloutStorage("rl", 4, 8, obs, [8], "cpu")
    options = dict(schedule="fixed", num_mini_batches=2, num_learning_epochs=2, device="cpu")
    native = PPO(actor, critic, storage, **options)
    with torch.inference_mode():
        for step in range(8):
            native.act(obs)
            dones = torch.tensor([step == 1, step == 3, step == 5, False])
            obs = _observations(4)
            if not uniform:
                obs["oracle"] = torch.tensor([[0.2, -0.1, 1.0]]).expand(4, -1).clone()
            native.process_env_step(obs, torch.randn(4), dones, {})
        native.compute_returns(obs)
    if std_output is not None:
        # Valid center actions expose variance collapse: the clipped PPO loss can
        # stay finite while the overflowing likelihood ratio poisons its gradient.
        storage.actions.zero_()
        mean, std = storage.distribution_params
        storage.actions_log_prob.copy_(
            torch.distributions.Normal(mean, std).log_prob(storage.actions).sum(-1, keepdim=True)
        )
        with torch.no_grad():
            projection.bias[8:].fill_(std_output)
    if not uniform:
        options["oracle_weight"] = 0
    adapter = (NistVisualPPO if uniform else NistOraclePPO)(
        copy.deepcopy(actor),
        copy.deepcopy(critic),
        copy.deepcopy(storage),
        **options,
    )
    expected = native.update()
    actual = adapter.update()
    if uniform:
        assert "oracle" not in actual
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-7)
    for source, target in ((actor, adapter.actor), (critic, adapter.critic)):
        for key, value in source.state_dict().items():
            assert value.isfinite().all()
            torch.testing.assert_close(target.state_dict()[key], value, rtol=1e-6, atol=1e-7)


def test_uniform_views_share_encoder_and_keep_order_without_changing_camera_pose(monkeypatch):
    from isaaceye.learning import dino

    from isaaclab_tasks.contrib.nist.mdp import vision as uniform

    encoders = []
    inputs = []

    class Backbone(torch.nn.Module):
        config = SimpleNamespace(patch_size=16)

        def __init__(self):
            super().__init__()
            encoders.append(self)

        def forward(self, pixel_values):
            inputs.append(pixel_values)
            return pixel_values[:, :, :2, 0].transpose(1, 2)

    monkeypatch.setattr(dino, "load_backbone", lambda *args: Backbone())
    cameras = {}
    captures = []
    for name, height, width, value in (("eye", 144, 256, 3), ("wrist_eye", 80, 128, 7)):
        cameras[name] = SimpleNamespace(
            data=SimpleNamespace(output={"rgb": torch.full((2, height, width, 3), value, dtype=torch.uint8)}),
            update=lambda *args, name=name, **kwargs: captures.append(name),
        )
    env = SimpleNamespace(scene=cameras, device="cpu", num_envs=2)
    from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import FactoryUniformWristSceneEnvCfg

    cfg = FactoryUniformWristSceneEnvCfg().observations.vision.tokens
    term = uniform.UniformDinoTokens(cfg, env)
    tokens = term(env, **cfg.params)
    assert len(encoders) == 1
    assert captures == ["eye", "wrist_eye"]
    assert [image.shape for image in inputs] == [(2, 3, 144, 256), (2, 3, 80, 128)]
    for image in inputs:
        torch.testing.assert_close(image, image[:, :, :1, :1].expand_as(image))
    assert torch.all(tokens[:, :2] < tokens[:, 2:])


@pytest.mark.parametrize("wrist", [False, True])
def test_uniform_baselines_keep_motor_recipe_without_gaze_or_oracle(wrist):
    from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_visual_cfg import FactoryUniformScenePPORunnerCfg
    from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import (
        FactoryUniformSceneEnvCfg,
        FactoryUniformWristSceneEnvCfg,
    )

    cfg = resolve_presets((FactoryUniformWristSceneEnvCfg if wrist else FactoryUniformSceneEnvCfg)())
    agent = FactoryUniformScenePPORunnerCfg()
    assert cfg.observations.proprio.gaze is None
    assert not hasattr(cfg.observations, "oracle")
    assert not hasattr(cfg.actions, "gaze")
    if wrist:
        assert cfg.scene.wrist_eye.update_latest_camera_pose
    assert agent.num_steps_per_env == 32
    assert agent.actor.use_mixed_precision
    assert cfg.observations.vision.tokens.params["camera_names"] == (("eye", "wrist_eye") if wrist else ("eye",))


def test_recurrent_padding_allocates_only_current_minibatch():
    from rsl_rl.utils import split_and_pad_trajectories

    from isaaclab_tasks.contrib.nist.config.agents.storage import RecurrentRolloutStorage

    storage = RecurrentRolloutStorage("distillation", 6, 8, _observations(6), [10], "cpu")
    storage.observations["vision"].normal_()
    storage.dones[::2, ::2] = 1
    padded, masks = split_and_pad_trajectories(storage.observations, storage.dones)
    first = 0
    for batch in storage.recurrent_mini_batch_generator(3, 1):
        count = batch.masks.shape[1]
        torch.testing.assert_close(batch.observations["vision"], padded["vision"][:, first : first + count])
        torch.testing.assert_close(batch.masks, masks[:, first : first + count])
        tensor = batch.observations["vision"]
        bound = 8 * (count + 1) * tensor.shape[-2] * tensor.shape[-1] * tensor.element_size()
        assert tensor.untyped_storage().nbytes() <= bound
        first += count


class _MeshAsset:
    def __init__(self, variant_ids: torch.Tensor):
        self.device = "cpu"
        self.num_instances = len(variant_ids)
        self.num_mesh_variants = len(ASSEMBLY_VARIANTS)
        self.mesh_variant_ids = SimpleNamespace(torch=variant_ids.clone())

    def write_mesh_variant_to_sim(self, variant_ids: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.mesh_variant_ids.torch[env_ids] = variant_ids


def _variant_context() -> tuple[AssemblyVariantContext, _MeshAsset, _MeshAsset]:
    ids = torch.arange(len(ASSEMBLY_VARIANTS), dtype=torch.int32)
    fixed, held = _MeshAsset(ids), _MeshAsset(ids)
    env = SimpleNamespace(
        device="cpu",
        num_envs=len(ids),
        scene={
            "fixed_asset": fixed,
            "held_asset": held,
        },
    )
    cfg = EventTermCfg(
        func=AssemblyVariantContext,
        mode="startup",
        params={
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "variant_names": ASSEMBLY_VARIANT_NAMES,
        },
    )
    return AssemblyVariantContext(cfg, env), fixed, held


def _observations(batch: int = 3) -> TensorDict:
    return TensorDict({"vision": torch.randn(batch, 8, 12), "proprio": torch.randn(batch, 5)}, [batch])


def _model(obs: TensorDict, **kwargs) -> VisualRecurrentModel:
    return VisualRecurrentModel(
        obs,
        {"student": ["proprio", "vision"]},
        "student",
        8,
        fusion_width=16,
        fusion_heads=2,
        fusion_dim=8,
        rnn_hidden_dim=16,
        **kwargs,
    )


def test_fusion_matches_fovi_when_language_is_masked() -> None:
    torch.manual_seed(8)
    fusion = VisionFusion(12, 8, width=16, heads=2)
    reference = LanguageVisionFusion(12, 6, 8, 2, width=16, heads=2)
    reference.load_state_dict(
        {
            **reference.state_dict(),
            **{k: v for k, v in fusion.state_dict().items() if k != "allowed"},
        }
    )
    vision = torch.randn(3, 8, 12)
    expected = reference(vision, torch.randn(3, 2, 6), torch.ones(3, 2, dtype=torch.bool))
    torch.testing.assert_close(fusion(vision), expected)
    assert not torch.allclose(fusion(vision), fusion(vision.flip(1)))


def test_memory_changes_actions_and_selective_reset_isolated() -> None:
    torch.manual_seed(12)
    obs = _observations()
    model = _model(obs).eval()
    with torch.no_grad():
        first = model(obs)
        second = model(obs)
        assert not torch.allclose(first, second)
        previous = model.get_hidden_state().clone()
        model.reset(torch.tensor([True, False, False]))
        torch.testing.assert_close(model.get_hidden_state()[:, 1:], previous[:, 1:])
        third = model(obs)
        torch.testing.assert_close(first[0], third[0])


def test_tbptt_reaches_previous_vision_and_detaches_at_boundary() -> None:
    obs = _observations()
    model = _model(obs)
    earlier = obs.clone().requires_grad_(True)
    model(earlier)
    model(obs).square().mean().backward()
    assert earlier["vision"].grad.abs().sum() > 0
    assert model.fusion.cls.grad.abs().sum() > 0
    assert model.fusion.spatial_projection.weight.grad.abs().sum() > 0
    model.detach_hidden_state()
    assert model.get_hidden_state().grad_fn is None


def test_privileged_groups_cannot_enter_student() -> None:
    obs = _observations()
    with pytest.raises(ValueError, match="only proprio and vision"):
        VisualRecurrentModel(obs, {"student": ["proprio", "vision", "policy"]}, "student", 8)
    model = _model(obs).eval()
    obs["policy"] = torch.randn(3, 150)
    obs["perception"] = torch.randn(3, 2304)
    with torch.no_grad():
        expected = model(obs)
        model.reset()
        obs["policy"] *= 100
        obs["perception"] *= 100
        torch.testing.assert_close(model(obs), expected)


@pytest.mark.parametrize(
    ("rollout_steps", "gradient_length", "use_mixed_precision", "device"),
    [(8, 4, False, "cpu"), (1, 1, True, "cpu"), (1, 1, True, "cuda")],
)
def test_dagger_updates_fusion_and_memory_across_episode_boundaries(
    rollout_steps: int, gradient_length: int, use_mixed_precision: bool, device: str
) -> None:
    from rsl_rl.algorithms import Distillation
    from rsl_rl.models import MLPModel

    from isaaclab_tasks.contrib.nist.config.agents.storage import RecurrentRolloutStorage as RolloutStorage

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required to exercise BF16 AMP.")
    obs = _observations().to(device)
    student = _model(obs, use_mixed_precision=use_mixed_precision).to(device)
    teacher = MLPModel(obs, {"teacher": ["proprio"]}, "teacher", 8, hidden_dims=[16]).to(device)
    projection_dtypes = []
    teacher_autocast = []
    student.fusion.vision_projection.register_forward_hook(
        lambda module, inputs, output: projection_dtypes.append(output.dtype)
    )
    teacher.register_forward_pre_hook(lambda module, inputs: teacher_autocast.append(torch.is_autocast_enabled(device)))
    before = {name: value.detach().clone() for name, value in student.named_parameters()}
    teacher_before = {name: value.detach().clone() for name, value in teacher.named_parameters()}
    assert torch.count_nonzero(student.output_std) == 0
    storage = RolloutStorage("distillation", 3, rollout_steps, obs, [8], device=device)
    algorithm = Distillation(
        student, teacher, storage, gradient_length=gradient_length, max_grad_norm=1.0, device=device
    )
    for update in range(16 // rollout_steps):
        with torch.inference_mode():
            for step in range(rollout_steps):
                assert algorithm.act(obs).dtype == torch.float32
                elapsed = update * rollout_steps + step
                dones = torch.tensor([elapsed == 2, elapsed == 5, False], device=device)
                algorithm.process_env_step(obs, torch.zeros(3, device=device), dones, {})
        assert torch.isfinite(torch.tensor(algorithm.update()["behavior"]))
        hidden = student.get_hidden_state()
        assert hidden.grad_fn is None
        assert torch.count_nonzero(hidden[:, -1]) > 0
        assert torch.count_nonzero(hidden[:, dones]) == 0
    after = dict(student.named_parameters())
    for name in ("fusion.cls", "fusion.spatial_projection.weight", "rnn.rnn.weight_hh_l0"):
        assert not torch.equal(before[name], after[name])
    for name, value in teacher.named_parameters():
        torch.testing.assert_close(value, teacher_before[name])
        assert value.grad is None
    expected_dtype = torch.bfloat16 if use_mixed_precision and device == "cuda" else torch.float32
    assert set(projection_dtypes) == {expected_dtype}
    assert not any(teacher_autocast)
    assert all(parameter.dtype == torch.float32 for parameter in student.parameters())
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in student.parameters())


def test_padded_recurrent_batch_matches_online_steps() -> None:
    from rsl_rl.utils import split_and_pad_trajectories

    model = _model(_observations()).eval()
    observations = torch.stack([_observations() for _ in range(5)])
    dones = torch.zeros(5, 3, 1, dtype=torch.bool)
    dones[1, 0] = True
    dones[3, 1] = True
    outputs = []
    with torch.no_grad():
        for step in range(5):
            outputs.append(model(observations[step]))
            model.reset(dones[step, :, 0])
        padded, masks = split_and_pad_trajectories(observations, dones)
        hidden = torch.zeros(1, padded.batch_size[1], 16)
        actual = model(padded, masks=masks, hidden_state=hidden)
    torch.testing.assert_close(actual, torch.stack(outputs))


def test_recurrent_padding_does_not_enter_visual_fusion_or_its_gradients() -> None:
    import copy

    from rsl_rl.utils import split_and_pad_trajectories

    model = _model(_observations()).eval()
    reference = copy.deepcopy(model)
    observations = torch.stack([_observations() for _ in range(5)])
    dones = torch.zeros(5, 3, 1, dtype=torch.bool)
    dones[1, 0] = True
    dones[3, 1] = True
    padded, masks = split_and_pad_trajectories(observations, dones)
    hidden = torch.zeros(1, padded.batch_size[1], 16)
    expected = reference(padded, masks=masks, hidden_state=hidden.clone())
    expected.square().sum().backward()
    # Invalid frames must not contaminate valid outputs or parameter gradients.
    for value in padded.values():
        value[~masks] = float("nan")
    actual = model(padded, masks=masks, hidden_state=hidden.clone())
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
        if expected_parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, expected_parameter.grad)


def test_goal_fixation_uses_each_variants_offset_and_world_pose() -> None:
    context, fixed, _ = _variant_context()
    count = fixed.num_instances
    fixed.data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.randn(count, 3)),
        root_quat_w=SimpleNamespace(torch=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(count, -1)),
    )
    camera = SimpleNamespace(
        cfg=SimpleNamespace(offset=SimpleNamespace(rot=(0.0, 0.0, 0.0, 1.0))),
        get_world_positions=lambda: torch.tensor([0.0, 0.0, 5.0]).expand(count, -1),
    )
    env = SimpleNamespace(
        scene={"eye": camera, "fixed_asset": fixed},
        device="cpu",
        num_envs=count,
        event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=context)),
    )
    from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS

    offsets = torch.tensor([variant.fixed_tip.pos for variant in ASSEMBLY_VARIANTS])
    target = fixed.data.root_pos_w.torch + quat_apply(fixed.data.root_quat_w.torch, offsets)
    tilt, pan = goal_gaze_angles(env).unbind(-1)
    direction = torch.stack((-tilt.cos() * pan.sin(), -tilt.sin(), tilt.cos() * pan.cos()), -1)
    expected = torch.nn.functional.normalize(
        (target - camera.get_world_positions()) * torch.tensor([1, -1, -1]), dim=-1
    )
    torch.testing.assert_close(direction, expected)
    before = goal_gaze_angles(env)
    fixed.mesh_variant_ids.torch.copy_(fixed.mesh_variant_ids.torch.roll(1))
    assert not torch.allclose(before, goal_gaze_angles(env))


def test_grasp_gate_requires_both_fingers_confirmation_and_resets_independently() -> None:
    from isaaclab.managers import EventTermCfg

    from isaaclab_tasks.contrib.nist.mdp.grasp import GraspFixationContext

    forces = torch.zeros(3, 2, 3)
    env = SimpleNamespace(
        num_envs=3,
        device="cpu",
        scene={
            name: SimpleNamespace(
                data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=forces[:, i : i + 1, None]))
            )
            for i, name in enumerate(("left_finger_target_contact", "right_finger_target_contact"))
        },
    )
    cfg = EventTermCfg(
        func=GraspFixationContext,
        mode="startup",
        params={"force_threshold": 0.05, "confirmation_steps": 2},
    )
    gate = GraspFixationContext(cfg, env)
    forces[0, :, 0] = 0.1
    forces[1, 0, 0] = 0.1
    assert not gate.update(env).any()  # Context must never terminate an episode.
    assert not gate.grasped.any()
    gate.update(env)
    assert gate.grasped.tolist() == [True, False, False]
    # A single missed contact does not switch gaze; sustained loss must do so.
    forces.zero_()
    gate.update(env)
    assert gate.grasped.tolist() == [True, False, False]
    gate.update(env)
    assert not gate.grasped.any()
    # Single-finger contact cannot maintain/reacquire a grasp.
    forces[0, 0, 0] = 0.1
    gate.update(env)
    gate.update(env)
    assert not gate.grasped.any()
    forces[0, :, 0] = 0.1
    forces[2, :, 0] = 0.1
    gate.update(env)
    assert not gate.grasped.any()
    gate.update(env)
    assert gate.grasped.tolist() == [True, False, True]
    forces.zero_()
    gate.update(env)
    gate.reset(torch.tensor([0, 1]))
    assert gate.grasped.tolist() == [False, False, True]
    assert gate.grasp_count.tolist() == [0, 0, 0]
    assert gate.release_count.tolist() == [0, 0, 1]


def test_grasp_gated_fixation_tracks_target_then_goal_for_every_variant() -> None:
    from isaaclab_tasks.contrib.nist.mdp.vision import (
        GraspGatedDinoTokens,
        fixation_position_w,
        grasp_gated_gaze_angles,
    )

    context, fixed, held = _variant_context()
    count = fixed.num_instances
    for asset in (fixed, held):
        asset.data = SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=torch.randn(count, 3)),
            root_quat_w=SimpleNamespace(torch=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(count, -1)),
        )
    gate = SimpleNamespace(grasped=torch.arange(count) % 2 == 0)
    camera = SimpleNamespace(
        cfg=SimpleNamespace(offset=SimpleNamespace(rot=(0.0, 0.0, 0.0, 1.0))),
        get_world_positions=lambda: torch.tensor([0.0, 0.0, 5.0]).expand(count, -1),
    )
    contexts = {"assembly_variants": context, "grasp_fixation": gate}
    env = SimpleNamespace(
        scene={"eye": camera, "fixed_asset": fixed, "held_asset": held},
        device="cpu",
        num_envs=count,
        extras={},
        event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=contexts[name])),
    )
    from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS

    def expected_target():
        variants = [ASSEMBLY_VARIANTS[i] for i in context.variant_ids.tolist()]
        target = held.data.root_pos_w.torch + torch.tensor([v.held_grasp_middle.pos for v in variants])
        goal = fixed.data.root_pos_w.torch + torch.tensor([v.fixed_tip.pos for v in variants])
        return torch.where(gate.grasped[:, None], goal, target)

    torch.testing.assert_close(fixation_position_w(env), expected_target())
    gate.grasped.logical_not_()
    fixed.mesh_variant_ids.torch.copy_(fixed.mesh_variant_ids.torch.roll(1))
    held.data.root_pos_w.torch.add_(torch.tensor([0.3, -0.2, 0.1]))
    torch.testing.assert_close(fixation_position_w(env), expected_target())
    tilt, pan = grasp_gated_gaze_angles(env).unbind(-1)
    direction = torch.stack((-tilt.cos() * pan.sin(), -tilt.sin(), tilt.cos() * pan.cos()), -1)
    expected = torch.nn.functional.normalize(
        (expected_target() - camera.get_world_positions()) * torch.tensor([1, -1, -1]), dim=-1
    )
    torch.testing.assert_close(direction, expected)
    cfg = resolve_presets(FactoryFoveatedEnvCfg())
    assert cfg.observations.proprio.gaze.func is grasp_gated_gaze_angles
    assert cfg.observations.vision.tokens.func is GraspGatedDinoTokens
    assert cfg.events.grasp_fixation.params["confirmation_steps"] == 2
    for name in ("left_finger_target_contact", "right_finger_target_contact"):
        assert getattr(cfg.scene, name).filter_prim_paths_expr == ["{ENV_REGEX_NS}/HeldAsset/.*"]


def test_student_has_current_inputs_and_teacher_preserves_history() -> None:
    cfg = resolve_presets(FactoryFoveatedEnvCfg())
    assert cfg.observations.policy.joint_pos.history_length == 5
    assert cfg.observations.proprio.joint_pos.history_length == 0
    assert cfg.observations.proprio.prev_action.history_length == 0
    assert cfg.scene.eye.foveated_res == 128
    assert cfg.scene.eye.fixed_software_fov


def test_camera_tuner_converts_full_pose_without_reversing_optical_axis(tmp_path) -> None:
    import json

    from scipy.spatial.transform import Rotation

    from isaaclab_tasks.contrib.nist.utils.camera import (
        load_pose,
        opengl_to_viser,
        pose_document,
        viser_to_opengl,
    )

    # A camera looking along world +Z has identity OpenCV and a half-turn OpenGL frame.
    np.testing.assert_allclose(viser_to_opengl(np.array([1, 0, 0, 0])), [-1, 0, 0, 0], atol=1e-7)
    for euler in ([0, 0, 0], [24, -36, 123], [90, 0, -70]):
        rotation = Rotation.from_euler("xyz", euler, degrees=True)
        wxyz = opengl_to_viser(rotation.as_quat())
        cv = Rotation.from_quat(wxyz[[1, 2, 3, 0]])
        np.testing.assert_allclose(cv.apply([0, 0, 1]), rotation.apply([0, 0, -1]), atol=1e-7)
        np.testing.assert_allclose(
            Rotation.from_quat(viser_to_opengl(wxyz)).as_matrix(), rotation.as_matrix(), atol=1e-7
        )
        document = pose_document([0.8, -0.3, 0.7], rotation.as_quat())
        path = tmp_path / "camera_pose.json"
        path.write_text(json.dumps(document))
        restored = load_pose(path)
        np.testing.assert_allclose(restored["position"], [0.8, -0.3, 0.7])
        np.testing.assert_allclose(restored["quaternion_xyzw"], rotation.as_quat())


def test_camera_tuner_aims_at_goal_including_vertical_views() -> None:
    from scipy.spatial.transform import Rotation

    from isaaclab_tasks.contrib.nist.utils.camera import look_at_opengl

    goal = np.array([0.65, 0.0, 0.04])
    for position in (np.array([1.0, 0.35, 0.45]), goal + [0, 0, 0.5], goal - [0, 0, 0.5]):
        forward = Rotation.from_quat(look_at_opengl(position, goal)).apply([0, 0, -1])
        np.testing.assert_allclose(forward, (goal - position) / np.linalg.norm(goal - position), atol=1e-7)


def test_camera_tuner_rejects_invalid_saved_poses(tmp_path) -> None:
    import json

    from isaaclab_tasks.contrib.nist.utils.camera import load_pose, pose_document

    for position, quaternion in (([float("nan"), 0, 0], [0, 0, 0, 1]), ([0, 0, 0], [0, 0, 0, 0])):
        with pytest.raises(ValueError):
            pose_document(position, quaternion)
    path = tmp_path / "camera_pose.json"
    path.write_text(json.dumps({"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1], "convention": "ros"}))
    with pytest.raises(ValueError, match="OpenGL"):
        load_pose(path)


def test_preview_foveation_preserves_default_and_reaches_uniform_sampling() -> None:
    from isaaceye.sensors.pooling import build_lowres_coords

    from isaaclab_tasks.contrib.nist.utils.camera import foveation_cmf

    cfg = resolve_presets(FactoryFoveatedEnvCfg()).scene.eye
    assert foveation_cmf(1) == pytest.approx(cfg.cmf_a)
    assert foveation_cmf(2) < foveation_cmf(1) < foveation_cmf(0.5) < foveation_cmf(0)
    cfg.cmf_a = foveation_cmf(0)
    uniform, _ = build_lowres_coords(cfg, "cpu")
    torch.testing.assert_close(uniform.cartesian, uniform.visual_to_native(uniform.cartesian), atol=2e-7, rtol=0)
    for strength in (-1, 3, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Foveation strength"):
            foveation_cmf(strength)


def test_foveated_board_center_accounts_for_authored_rotation() -> None:
    from scipy.spatial.transform import Rotation

    from isaaclab_tasks.contrib.nist.assembly_keypoints import NIST_BOARD_CFG

    board = resolve_presets(FactoryFoveatedEnvCfg()).scene.nistboard
    center = np.asarray(board.init_state.pos) + Rotation.from_quat(board.init_state.rot).apply(
        NIST_BOARD_CFG.nist_board_center.pos
    )
    from isaaclab_tasks.contrib.nist.config.lab_bench_cfg import LAB_TASKBOARD_CENTER

    np.testing.assert_allclose(center, LAB_TASKBOARD_CENTER, atol=1e-7)


@pytest.mark.parametrize(
    ("device", "distribution"),
    [
        ("cpu", "GaussianDistribution"),
        ("cuda", "GaussianDistribution"),
        ("cuda", "HeteroscedasticGaussianDistribution"),
    ],
)
def test_recurrent_oracle_ppo_supervises_only_gaze_with_aligned_reset_labels(device, distribution):
    from rsl_rl.models import MLPModel
    from rsl_rl.utils import unpad_trajectories

    from isaaclab_tasks.contrib.nist.config.agents.ppo import NistOraclePPO
    from isaaclab_tasks.contrib.nist.config.agents.storage import RecurrentRolloutStorage as RolloutStorage

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for AMP.")
    torch.manual_seed(19)
    obs = _observations(4).to(device)
    obs["oracle"] = torch.tensor([[0.7, -0.3, 1.0]], device=device).expand(4, -1).clone()
    actor = _model(
        obs,
        use_mixed_precision=True,
        distribution_cfg={"class_name": distribution, "init_std": 0.3},
    ).to(device)
    critic = MLPModel(obs, {"critic": ["proprio"]}, "critic", 1, hidden_dims=[16]).to(device)
    storage = RolloutStorage("rl", 4, 8, obs, [8], device)
    algorithm = NistOraclePPO(
        actor,
        critic,
        storage,
        device=device,
        schedule="fixed",
        num_mini_batches=2,
        num_learning_epochs=1,
        value_loss_coef=0,
        entropy_coef=0,
        learning_rate=1e-3,
    )
    with torch.inference_mode():
        for step in range(8):
            algorithm.act(obs)
            assert actor.output_mean.dtype == torch.float32
            assert actor.output_std.dtype == torch.float32
            assert actor.output_entropy.dtype == torch.float32
            dones = torch.tensor([step == 1, step == 3, step == 5, False], device=device)
            obs = _observations(4).to(device)
            obs["oracle"] = torch.tensor([[0.7, -0.3, 1.0]], device=device).expand(4, -1).clone()
            algorithm.process_env_step(obs, torch.zeros(4, device=device), dones, {})
        algorithm.compute_returns(obs)
    # Isolate the oracle contribution: no motor PPO, critic or entropy gradient.
    storage.advantages = torch.zeros_like(storage.advantages)
    before = {k: v.detach().clone() for k, v in actor.named_parameters()}
    losses = algorithm.update()
    assert losses["oracle"] > 0 and losses["oracle_valid"] == 1
    assert all(np.isfinite(v) for v in losses.values())
    after = dict(actor.named_parameters())
    head_index = len(actor.mlp) - (2 if isinstance(actor.mlp[-1], torch.nn.Unflatten) else 1)
    head = f"mlp.{head_index}.weight"
    torch.testing.assert_close(before[head][:6], after[head][:6], rtol=0, atol=0)
    assert not torch.equal(before[head][6:8], after[head][6:8])
    for name in ("fusion.cls", "fusion.spatial_projection.weight", "rnn.rnn.weight_hh_l0"):
        assert not torch.equal(before[name], after[name])
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())
    # Padded labels are unpadded back to the action order before supervision.
    for step in range(8):
        storage.observations["oracle"][step, :, 0] = step + torch.arange(4, device=device) * 10
    for i, batch in enumerate(storage.recurrent_mini_batch_generator(2, num_epochs=1)):
        labels = unpad_trajectories(batch.observations["oracle"], batch.masks)
        torch.testing.assert_close(labels, storage.observations["oracle"][:, i * 2 : (i + 1) * 2])


def test_learned_gaze_config_preserves_motor_inputs_rewards_and_oracle_isolation():
    from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_visual_cfg import FactoryFoveatedOraclePPORunnerCfg
    from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import FactoryFoveatedOracleEnvCfg
    from isaaclab_tasks.contrib.nist.mdp.gaze import (
        LearnedGazeDinoTokens,
        commanded_gaze_angles,
        motor_action_l2,
        motor_action_rate_l2,
        motor_last_action,
    )
    from isaaclab_tasks.contrib.nist.mdp.rewards import action_l2_clamped, action_rate_l2_clamped

    cfg = FactoryFoveatedOracleEnvCfg()
    assert cfg.observations.vision.tokens.func is LearnedGazeDinoTokens
    assert cfg.observations.proprio.gaze.func is commanded_gaze_angles
    assert cfg.observations.oracle is not None
    assert all("oracle" not in groups for groups in FactoryFoveatedOraclePPORunnerCfg().obs_groups.values())
    assert FactoryFoveatedEnvCfg().observations.vision.tokens.func is not LearnedGazeDinoTokens
    manager = SimpleNamespace(action=torch.randn(3, 10) * 10, prev_action=torch.randn(3, 10) * 10)
    env = SimpleNamespace(action_manager=manager)
    motor_env = SimpleNamespace(
        action_manager=SimpleNamespace(action=manager.action[:, :8], prev_action=manager.prev_action[:, :8])
    )
    torch.testing.assert_close(motor_action_l2(env), action_l2_clamped(motor_env))
    torch.testing.assert_close(motor_action_rate_l2(env), action_rate_l2_clamped(motor_env))
    torch.testing.assert_close(motor_last_action(env), manager.action[:, :8])


def test_learned_gaze_executes_only_policy_actions_and_oracle_matches_camera_frame():
    from isaaclab_tasks.contrib.nist.config.camera_cfg import BASLER_CALIBRATION, CAMERA_ROTATION
    from isaaclab_tasks.contrib.nist.mdp.actions_cfg import NistGazeActionCfg

    camera = SimpleNamespace(
        cfg=SimpleNamespace(offset=SimpleNamespace(rot=CAMERA_ROTATION), camera_calibration=BASLER_CALIBRATION),
        get_world_positions=lambda: torch.zeros(2, 3),
    )
    camera.set_calibrated_angles = lambda angles: setattr(camera, "command", angles.clone())
    env = SimpleNamespace(num_envs=2, device="cpu", scene={"robot": object(), "eye": camera})
    gaze = instantiate(NistGazeActionCfg(), env)
    desired = torch.tensor([[0.2, -0.1], [-0.1, 0.15]])
    tilt, pan = desired.unbind(-1)
    ros = torch.stack((-tilt.cos() * pan.sin(), -tilt.sin(), tilt.cos() * pan.cos()), -1)
    target = quat_apply(torch.tensor(CAMERA_ROTATION).expand(2, -1), ros * torch.tensor([1, -1, -1]))
    for _ in range(3):
        before = gaze.processed_actions.clone()
        actions, valid = gaze.oracle(target)
        assert valid.all()
        torch.testing.assert_close(gaze.processed_actions, before)
        gaze.process_actions(actions)
    torch.testing.assert_close(gaze.processed_actions, desired)
    torch.testing.assert_close(camera.command, desired)
    assert gaze.fixation_error(target).abs().max() < 1e-6
    gaze.reset(torch.tensor([0]))
    torch.testing.assert_close(gaze.processed_actions[0], torch.zeros(2))
    torch.testing.assert_close(gaze.processed_actions[1], desired[1])
    gaze.process_actions(torch.zeros(2, 2))
    torch.testing.assert_close(gaze.processed_actions[0], torch.zeros(2))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_oracle_distillation_recurrent_updates_keep_teacher_frozen_and_labels_aligned(device):
    from rsl_rl.models import MLPModel
    from rsl_rl.utils import unpad_trajectories

    from isaaclab_tasks.contrib.nist.config.agents.distillation import NistOracleDistillation
    from isaaclab_tasks.contrib.nist.config.agents.storage import RecurrentRolloutStorage as RolloutStorage

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for AMP.")
    torch.manual_seed(23)
    obs = _observations(4).to(device)
    obs["oracle"] = torch.tensor([[0.6, -0.2, 1.0]], device=device).expand(4, -1).clone()
    student = VisualRecurrentModel(
        obs,
        {"student": ["proprio", "vision"]},
        "student",
        10,
        fusion_width=16,
        fusion_heads=2,
        fusion_dim=8,
        rnn_hidden_dim=16,
        use_mixed_precision=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3},
    ).to(device)
    teacher = MLPModel(obs, {"teacher": ["proprio"]}, "teacher", 8, hidden_dims=[16]).to(device)
    teacher.requires_grad_(False)
    storage = RolloutStorage("distillation", 4, 32, obs, [10], device)
    algorithm = NistOracleDistillation(
        student,
        teacher,
        storage,
        gradient_length=32,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=1e-3,
        device=device,
    )
    original_teacher = {k: v.clone() for k, v in teacher.state_dict().items()}
    before = {k: v.clone() for k, v in student.named_parameters()}
    with torch.inference_mode():
        for step in range(32):
            actions = algorithm.act(obs)
            torch.testing.assert_close(actions[:, :8], student.output_mean[:, :8].float())
            torch.testing.assert_close(algorithm.transition.privileged_actions[:, :8], teacher(obs))
            assert not torch.equal(actions[:, 8:], student.output_mean[:, 8:])
            dones = torch.tensor([step == 7, step == 11, step == 23, False], device=device)
            obs = _observations(4).to(device)
            obs["oracle"] = torch.tensor([[0.6, -0.2, 1.0]], device=device).expand(4, -1).clone()
            algorithm.process_env_step(obs, torch.zeros(4, device=device), dones, {})
    for index, batch in enumerate(storage.recurrent_mini_batch_generator(2, 1)):
        torch.testing.assert_close(batch.privileged_actions, storage.privileged_actions[:, index * 2 : index * 2 + 2])
        torch.testing.assert_close(
            unpad_trajectories(batch.observations["oracle"], batch.masks),
            storage.observations["oracle"][:, index * 2 : index * 2 + 2],
        )
    hidden_before = student.get_hidden_state().clone()
    losses = algorithm.update()
    assert losses["behavior"] > 0 and losses["oracle"] > 0 and losses["oracle_valid"] == 1
    assert all(np.isfinite(value) for value in losses.values())
    torch.testing.assert_close(student.get_hidden_state(), hidden_before)
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(value, original_teacher[key], rtol=0, atol=0)
    after = dict(student.named_parameters())
    for name in ("fusion.cls", "fusion.spatial_projection.weight", "rnn.rnn.weight_hh_l0"):
        assert not torch.equal(before[name], after[name])
    torch.testing.assert_close(before["distribution.std_param"][:8], after["distribution.std_param"][:8])
    assert not torch.equal(before["distribution.std_param"][-2:], after["distribution.std_param"][-2:])
    assert all(p.grad is None for p in teacher.parameters())


def test_oracle_distillation_matches_ppo_recipe_and_keeps_privileged_groups_out_of_student():
    from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_visual_cfg import (
        FactoryFoveatedOracleDaggerRunnerCfg,
        FactoryFoveatedOraclePPORunnerCfg,
    )

    bc, ppo = FactoryFoveatedOracleDaggerRunnerCfg(), FactoryFoveatedOraclePPORunnerCfg()
    assert bc.num_steps_per_env == bc.algorithm.gradient_length == ppo.num_steps_per_env == 32
    assert bc.student.to_dict() == ppo.actor.to_dict()
    assert bc.obs_groups["student"] == ppo.obs_groups["actor"] == ["proprio", "vision"]
    assert bc.obs_groups["teacher"] == ["policy", "perception"]
    for field in (
        "num_learning_epochs",
        "num_mini_batches",
        "learning_rate",
        "oracle_weight",
        "oracle_std",
    ):
        assert getattr(bc.algorithm, field) == getattr(ppo.algorithm, field)


@pytest.mark.parametrize("reset_midway", [False, True])
def test_32_step_bptt_reaches_early_vision_but_stops_at_episode_reset(reset_midway):
    from rsl_rl.utils import split_and_pad_trajectories

    torch.manual_seed(31)
    model = _model(_observations(1))
    observations = torch.stack([_observations(1) for _ in range(32)])
    observations["vision"].requires_grad_()
    dones = torch.zeros(32, 1, 1, dtype=torch.bool)
    dones[15, 0] = reset_midway
    padded, masks = split_and_pad_trajectories(observations, dones)
    hidden = torch.zeros(1, padded.batch_size[1], 16)
    prediction = model(padded, masks=masks, hidden_state=hidden)
    prediction[-1].square().sum().backward()
    gradients = observations["vision"].grad
    assert gradients[-1].abs().sum() > 0
    if reset_midway:
        assert torch.count_nonzero(gradients[:16]) == 0
        assert gradients[16].abs().sum() > 0
    else:
        assert gradients[0].abs().sum() > 0


def test_teacher_preserves_privileged_actor_and_visual_reset_distribution():
    from isaaclab.sim import PreviewSurfaceCfg, UsdFileCfg

    from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import (
        FactoryStateTeacherPPORunnerCfg,
        FactoryVariantPPORunnerCfg,
    )
    from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import (
        FactoryFoveatedOracleEnvCfg,
        FrankaFactoryStateTeacherEnvCfg,
    )
    from isaaclab_tasks.contrib.nist.factory_variant_env_cfg import FactoryVariantEnvCfg

    teacher = resolve_presets(FrankaFactoryStateTeacherEnvCfg())
    visual = resolve_presets(FactoryFoveatedOracleEnvCfg(), {"legacy_scene", "legacy_camera"})
    agent = FactoryStateTeacherPPORunnerCfg()
    original = FactoryVariantPPORunnerCfg()
    default_spawn = UsdFileCfg(usd_path="unused.usd")

    assert type(teacher.scene.table.spawn.visual_material) is PreviewSurfaceCfg
    assert teacher.scene.board_material.spawn.diffuse_color == (0.62, 0.62, 0.59)
    for name in ("nistboard", "fixed_asset", "held_asset"):
        spawn = getattr(teacher.scene, name).spawn
        sources = spawn.assets_cfg if name in ("fixed_asset", "held_asset") else (spawn,)
        for source in sources:
            assert source.func == default_spawn.func and source.visual_material is None
            assert source.visual_material_bindings[""].startswith("/World/AlphaNist")
    for name in ASSEMBLY_VARIANT_NAMES:
        material = getattr(teacher.scene, f"fixed_{name}_material").spawn
        if name.startswith("nut_thread_"):
            assert material.diffuse_color == (0.25, 0.25, 0.24) and material.metallic == 0.85
        elif name in ("usba", "waterproof", "bnc", "dsub", "rj45"):
            assert material.diffuse_color == (0.78, 0.75, 0.68) and material.metallic == 0.0
        else:
            assert material.diffuse_color == (0.56, 0.58, 0.60) and material.metallic == 0.90
        held = getattr(teacher.scene, f"held_{name}_material").spawn
        assert held.diffuse_color == (0.56, 0.58, 0.60) and held.roughness == 0.27 and held.metallic == 0.90
    event = teacher.events.randomize_materials
    assert event.mode == "startup" and len(event.params["materials"]) == 41
    assert event.params["operation"] == {"color": "scale", "roughness": "add"}
    assert teacher.scene.eye is None
    assert not hasattr(teacher.observations, "vision")
    assert not hasattr(teacher.actions, "gaze")
    assert teacher.observations.policy.joint_pos.history_length == 5
    assert teacher.observations.to_dict().keys() == {"policy", "perception"}
    assert teacher.scene.nistboard.to_dict() == visual.scene.nistboard.to_dict()
    assert teacher.events.reset_strategies.to_dict() == visual.events.reset_strategies.to_dict()
    assert teacher.terminations.to_dict() == visual.terminations.to_dict()
    assert (
        teacher.terminations.progress_context.to_dict()
        == FactoryVariantEnvCfg().terminations.progress_context.to_dict()
    )
    assert teacher.episode_length_s == visual.episode_length_s == 14
    assert agent.actor.to_dict() == original.actor.to_dict()
    assert agent.critic.to_dict() == original.critic.to_dict()
    assert agent.algorithm.to_dict() == original.algorithm.to_dict()
    assert agent.num_steps_per_env == 32
    assert agent.max_iterations == 15000


def test_installed_task_discovery_keeps_isaaclab_as_alphanist_owner():
    """Isaac Lab owns discovery and rendering; MDP modules own manager terms only."""
    from importlib.util import find_spec

    import gymnasium as gym

    from isaaclab.cli import load_external_tasks

    from isaaclab_tasks.contrib.nist.config import franka_factory_camera_env_cfg as vision_cfg
    from isaaclab_tasks.contrib.nist.config import lab_material_cfg
    from isaaclab_tasks.contrib.nist.config.franka_factory_camera_env_cfg import FactoryFoveatedOracleEnvCfg
    from isaaclab_tasks.contrib.nist.mdp import realistic_lighting
    from isaaclab_tasks.contrib.nist.renderers import lab_panorama
    from isaaclab_tasks.utils import load_cfg_from_registry

    # Exercise the normal CLI plugin-loading boundary, after built-in registration.
    load_external_tasks()
    cfg = load_cfg_from_registry("IsaacEye-AlphaNIST-Foveated-Franka", "env_cfg_entry_point")
    assert isinstance(cfg, FactoryFoveatedOracleEnvCfg)
    assert not hasattr(vision_cfg, "_with_measured_lab")
    assert not hasattr(vision_cfg, "_camera_presets")
    assert not hasattr(lab_material_cfg, "LabSurfaceCfg")
    assert not hasattr(lab_material_cfg, "spawn_lab_surface")
    assert "brightness_variation" not in lab_material_cfg.STEEL_SURFACE.__dataclass_fields__
    assert "roughness_variation" not in lab_material_cfg.STEEL_SURFACE.__dataclass_fields__

    assert not hasattr(realistic_lighting, "spawn_realistic_lab_lights")
    assert not hasattr(vision_cfg.FactoryCameraEventCfg(), "realistic_lab_lights")
    assert not hasattr(lab_panorama, "LabPanoramaGroundCfg")
    assert find_spec("isaaclab_tasks.contrib.nist.mdp.lab_panorama") is None
    assert find_spec("isaaclab_tasks.contrib.nist.mdp.ovrtx_lab_panorama") is None
    assert gym.spec("IsaacEye-AlphaNIST-Foveated-Franka").entry_point == "isaaclab.envs:ManagerBasedRLEnv"


@pytest.mark.kitless
@pytest.mark.parametrize(
    "variant, historical",
    [
        ("foveated", "Foveated"),
        ("uniform_scene", "UniformScene"),
        ("uniform_wrist_scene", "UniformWristScene"),
    ],
)
def test_camera_training_presets_preserve_registered_recipes(variant, historical):
    """Every vision entry point shares measured defaults and explicit legacy settings."""
    import gymnasium as gym

    from isaaclab_tasks.utils import resolve_task_config

    for appearance in ("", ",legacy_scene,legacy_camera"):
        env, agent = resolve_task_config(
            "IsaacContrib-Factory-Variant-Camera-Franka",
            "rsl_rl_cfg_entry_point",
            overrides=[f"presets={variant}{appearance}"],
        )
        expected_env, expected_agent = resolve_task_config(
            f"IsaacEye-AlphaNIST-{historical}-Franka",
            "rsl_rl_cfg_entry_point",
            overrides=[f"presets={appearance[1:]}"] if appearance else [],
        )
        assert env.to_dict() == expected_env.to_dict()
        assert agent.to_dict() == expected_agent.to_dict()
        state_std_env, state_std_agent = resolve_task_config(
            "IsaacContrib-Factory-Variant-Camera-Franka",
            "rsl_rl_cfg_entry_point",
            overrides=[f"presets={variant}{appearance},state_dependent_std"],
        )
        assert state_std_env.to_dict() == env.to_dict()
        distribution = state_std_agent.actor.distribution_cfg
        assert distribution.class_name == "HeteroscedasticGaussianDistribution"
        assert distribution.init_std == agent.actor.distribution_cfg.init_std == 0.3
        assert distribution.std_type == "log" and distribution.std_range == (0.05, 2.0)
        state_std_agent.actor.distribution_cfg = agent.actor.distribution_cfg
        assert state_std_agent.to_dict() == agent.to_dict()
    assert "rsl_rl_dagger_cfg_entry_point" not in gym.spec("IsaacContrib-Factory-Variant-Camera-Franka").kwargs


@pytest.mark.kitless
def test_realistic_lab_composes_with_camera_and_layout_presets():
    from isaaclab_tasks.contrib.nist.config.camera_cfg import D415_SCENE_POSITION
    from isaaclab_tasks.utils import resolve_task_config

    task = "IsaacContrib-Factory-Variant-Camera-Franka"
    agent_entry = "rsl_rl_cfg_entry_point"
    default, agent = resolve_task_config(task, agent_entry, overrides=[])
    realistic, realistic_agent = resolve_task_config(task, agent_entry, overrides=["presets=realistic_lab"])
    warp_lab, warp_agent = resolve_task_config(task, agent_entry, overrides=["presets=realistic_lab_minimal"])
    ovrtx_lab, ovrtx_agent = resolve_task_config(
        task, agent_entry, overrides=["presets=realistic_lab_minimal", "renderer=ovrtx_minimal"]
    )
    path_traced_lab, path_traced_agent = resolve_task_config(
        task, agent_entry, overrides=["presets=realistic_lab_minimal", "renderer=ovrtx"]
    )
    optix_lab, optix_agent = resolve_task_config(
        task, agent_entry, overrides=["presets=realistic_lab_minimal", "renderer=newton_optix"]
    )
    wrist_lab, _ = resolve_task_config(
        task, agent_entry, overrides=["presets=uniform_wrist_scene", "renderer=ovrtx_minimal"]
    )
    legacy_scene, _ = resolve_task_config(task, agent_entry, overrides=["presets=legacy_scene,realistic_lab"])
    legacy_camera, _ = resolve_task_config(task, agent_entry, overrides=["presets=legacy_camera,realistic_lab"])

    assert default.scene.eye.offset.pos == realistic.scene.eye.offset.pos == D415_SCENE_POSITION
    assert realistic.scene.eye.camera_calibration == default.scene.eye.camera_calibration
    assert default.scene.mount_board is not None
    assert default.scene.nistboard.to_dict() == realistic.scene.nistboard.to_dict()
    assert default.actions.to_dict() == realistic.actions.to_dict()
    assert agent.to_dict() == realistic_agent.to_dict()
    assert default.scene.lab_lighting is None
    assert default.scene.eye.renderer_cfg.renderer_type == "newton_warp"
    assert realistic.scene.lab_lighting is not None and realistic.scene.dome_light is None
    assert realistic.scene.eye.renderer_cfg.renderer_type == "ovrtx"
    assert warp_lab.scene.eye.renderer_cfg.renderer_type == "newton_warp"
    assert warp_lab.scene.eye.renderer_cfg.enable_shadows
    assert optix_lab.scene.eye.renderer_cfg.renderer_type == "newton_optix"
    assert optix_lab.scene.eye.renderer_cfg.enable_shadows
    assert optix_lab.scene.eye.renderer_cfg.class_type == warp_lab.scene.eye.renderer_cfg.class_type
    assert optix_lab.scene.eye.offset == warp_lab.scene.eye.offset
    assert optix_agent.to_dict() == agent.to_dict()
    assert warp_lab.scene.ground.spawn.variants == ovrtx_lab.scene.ground.spawn.variants == {"floor": "panorama"}
    assert warp_lab.scene.lab_lighting is None and ovrtx_lab.scene.lab_lighting is None
    assert ovrtx_lab.scene.eye.renderer_cfg.renderer_type == "ovrtx"
    assert ovrtx_lab.scene.eye.data_types == ["simple_shading_full_mdl"]
    assert ovrtx_lab.scene.eye.renderer_cfg.enable_shadows
    assert warp_lab.scene.eye.offset.pos == ovrtx_lab.scene.eye.offset.pos == default.scene.eye.offset.pos
    assert warp_lab.scene.dome_light is None and warp_lab.scene.minimal_distant_light is None
    assert ovrtx_lab.scene.dome_light is None and ovrtx_lab.scene.minimal_distant_light is not None
    assert ovrtx_lab.scene.eye.render_settings["omni:rtx:rt:ambientLight:intensity"][1] > 0
    assert path_traced_lab.scene.eye.renderer_cfg.renderer_type == "ovrtx"
    assert path_traced_lab.scene.eye.data_types == ["rgb"]
    assert wrist_lab.scene.eye.data_types == wrist_lab.scene.wrist_eye.data_types == ["simple_shading_full_mdl"]
    assert wrist_lab.scene.depth_eye.data_types == ["distance_to_image_plane"]
    assert path_traced_lab.scene.minimal_distant_light == ovrtx_lab.scene.minimal_distant_light
    assert path_traced_lab.scene.dome_light.spawn.texture_file.endswith("lab_reference_floor.png")
    assert path_traced_lab.scene.ground.spawn.variants == {"floor": "panorama"}
    assert path_traced_lab.scene.lab_lighting is None
    assert path_traced_lab.events.randomize_lab_lights is None
    assert warp_agent.to_dict() == ovrtx_agent.to_dict() == path_traced_agent.to_dict() == agent.to_dict()
    assert legacy_scene.scene.mount_board is None
    assert legacy_scene.scene.eye.offset.pos == D415_SCENE_POSITION
    assert legacy_camera.scene.eye.offset.pos != D415_SCENE_POSITION
    assert legacy_camera.scene.nistboard.to_dict() == default.scene.nistboard.to_dict()

    # Exercise the ordinary USD asset boundary, including all panorama variants and both floor styles.
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab.sim import spawn_from_usd
    from isaaclab.sim.utils.stage import use_stage

    stage = Usd.Stage.CreateInMemory()
    lighting = realistic.scene.lab_lighting
    names = ("lab_reference", "lab_shades", "lab_adjacent", "lab_similar")
    paths = [f"/World/envs/env_{index}" for index in range(12)]
    with use_stage(stage):
        for index in (0, 1, 2, 3, 4, 8, 5, 9, 6, 10, 7, 11):
            path = paths[index]
            stage.DefinePrim(path, "Xform")
            spawn_from_usd(f"{path}/LabLighting", lighting.spawn.assets_cfg[index % 4])
        for index, path in enumerate(paths):
            rig = stage.GetPrimAtPath(f"{path}/LabLighting")
            assert rig.GetVariantSet("panorama").GetVariantSelection() == names[index % 4]
            assert len(rig.GetChildren()) == 6
            sky = rig.GetChild("Sky")
            assert sky.GetAttribute("inputs:intensity").Get() == (0 if index % 4 == 1 else 700)
            dome = rig.GetChild("Dome")
            texture = dome.GetAttribute("inputs:texture:file").Get()
            expected_texture = "lab_reference_floor" if index % 4 == 0 else names[index % 4]
            assert texture.resolvedPath.endswith(f"/{expected_texture}.png")
            assert dome.GetAttribute("xformOp:rotateZ").Get() == 9
            assert rig.GetChild("Ceiling0").GetAttribute("inputs:radius").Get() == pytest.approx(0.18)
        for style in ("panorama", "textured"):
            prim = spawn_from_usd(f"/Floor_{style}", warp_lab.scene.ground.spawn.replace(variants={"floor": style}))
            collider = stage.GetPrimAtPath(f"{prim.GetPath()}/GroundPlane/CollisionPlane")
            assert collider.IsA(UsdGeom.Plane) and collider.HasAPI(UsdPhysics.CollisionAPI)
            assert collider.GetAttribute("axis").Get() == "Z"
            assert stage.GetPrimAtPath(f"{prim.GetPath()}/Environment").IsActive() == (style == "textured")
            if style == "textured":
                shader = stage.GetPrimAtPath(f"{prim.GetPath()}/Looks/theGrid/Shader")
                assert shader.GetAttribute("inputs:diffuse_texture").Get().resolvedPath.endswith("/floor_albedo.png")
                assert shader.GetAttribute("inputs:reflection_roughness_constant").Get() == pytest.approx(0.68)

        from isaaclab_tasks.contrib.nist.mdp.realistic_lighting import RandomizeRealisticLabLights

        class Scene(dict):
            env_prim_paths = paths

        env = SimpleNamespace(
            scene=Scene(
                lab_lighting=SimpleNamespace(cfg=lighting.replace(prim_path="/World/envs/env_.*/LabLighting")),
                eye=object(),
            ),
            cfg=SimpleNamespace(seed=42),
            num_envs=12,
        )
        term = RandomizeRealisticLabLights(realistic.events.randomize_lab_lights, env)
        assert term.roots == [f"{path}/LabLighting" for path in paths]
        assert term.closed.tolist() == [index % 4 == 1 for index in range(12)]


@pytest.mark.kitless
def test_depth_screening_preserves_one_channel_and_does_not_mutate_camera_image():
    depth = torch.tensor([float("nan"), float("inf"), -1.0, 0.0, 0.04, 0.05, 1.0, 2.0, 2.01]).reshape(1, 1, 9, 1)
    original = depth.clone()
    image = preprocess_factory_depth(depth)
    torch.testing.assert_close(image, torch.tensor([0, 0, 0, 0, 0, 0.025, 0.5, 1, 0]).reshape(1, 1, 9, 1))
    torch.testing.assert_close(depth, original, equal_nan=True)


@pytest.mark.kitless
@pytest.mark.parametrize("near,far", [(0.0, 2.0), (2.0, 1.0), (0.05, float("inf"))])
def test_depth_rejects_invalid_limits(near, far):
    with pytest.raises(ValueError, match="Depth limits"):
        preprocess_factory_depth(torch.ones(1, 2, 2, 1), near=near, far=far)


@pytest.mark.kitless
def test_spatial_softmax_preserves_image_coordinate_convention():
    features = torch.full((1, 2, 3, 5), -100.0)
    features[0, 0, 0, -1] = 100.0
    features[0, 1, -1, 0] = 100.0
    coordinates = SpatialSoftmax2d(2, 3, 5)(features)
    torch.testing.assert_close(coordinates, torch.tensor([[1.0, -1.0, -1.0, 1.0]]))


@pytest.mark.kitless
def test_registered_depth_actor_uses_both_views_without_privileged_inputs():
    env, runner = resolve_task_config(
        "IsaacContrib-Factory-Variant-Depth-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    from isaaclab_tasks.contrib.nist import factory_depth_env_cfg

    assert type(env).__name__ == "FrankaFactoryDepthEnvCfg"
    assert not hasattr(factory_depth_env_cfg, "FactoryDepthSceneCfg")
    assert not hasattr(factory_depth_env_cfg, "_wrist_camera")
    assert not hasattr(factory_depth_env_cfg, "_HAND_PATH")
    observations = TensorDict(
        {
            "proprio": torch.randn(2, 85),
            "wrist_depth_1": torch.rand(2, 128, 128, 1),
            "wrist_depth_2": torch.rand(2, 128, 128, 1),
        },
        batch_size=[2],
    ).requires_grad_()
    cfg = runner.actor.to_dict()
    cfg.pop("class_name")
    actor = SimBaModel(observations, runner.obs_groups, "actor", 8, **cfg)
    actions = actor(observations)
    assert actions.shape == (2, 8)
    assert torch.isfinite(actions).all()
    actions.square().sum().backward()
    for name in ("wrist_depth_1", "wrist_depth_2"):
        assert observations[name].grad.abs().sum() > 0
    assert "policy" not in observations and "perception" not in observations
