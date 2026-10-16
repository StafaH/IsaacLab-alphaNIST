# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminal outcome attribution for mixed Factory distillation episodes."""

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.algorithms import Distillation

from isaaclab_tasks.contrib.nist.config.agents.mixed_rollout_distillation import MixedRolloutDistillation


def test_teacher_curriculum_boundaries_pause_and_resume(monkeypatch):
    monkeypatch.setattr(Distillation, "__init__", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(Distillation, "update", lambda self: {"behavior": 1.0})
    monkeypatch.setattr(Distillation, "save", lambda self: {})
    monkeypatch.setattr(Distillation, "load", lambda self, data, cfg, strict: cfg is None)
    algorithm = MixedRolloutDistillation(teacher_rollout_prob=0.95, teacher_rollout_prob_final=0.5)
    for updates, expected in ((0, 0.95), (5000, 0.95), (20000, 0.725), (35000, 0.5), (50000, 0.5)):
        algorithm.load({"iter": updates - 1})
        assert algorithm.teacher_rollout_prob == pytest.approx(expected)
    algorithm.load({"iter": 19999})
    algorithm.teacher_rollout_schedule_paused = True
    mask = torch.tensor([True, False])
    algorithm._teacher_episode_mask = mask.clone()
    algorithm.update()
    assert algorithm.teacher_rollout_prob == pytest.approx(0.725)
    assert torch.equal(algorithm._teacher_episode_mask, mask)
    checkpoint = {**algorithm.save(), "iter": 29999}
    resumed = MixedRolloutDistillation(teacher_rollout_prob=0.95, teacher_rollout_prob_final=0.5)
    resumed.load(checkpoint)
    assert resumed.teacher_rollout_schedule_updates == 20000
    assert resumed.teacher_rollout_schedule_paused
    resumed.teacher_rollout_schedule_paused = False
    resumed.update()
    assert resumed.teacher_rollout_prob < 0.725
    resumed.load({"iter": 0}, {"iteration": False})
    assert resumed.teacher_rollout_schedule_updates == 20001
    constant = MixedRolloutDistillation(teacher_rollout_prob=0.95)
    constant.load({"iter": 99999})
    constant.update()
    assert constant.teacher_rollout_prob == 0.95


@pytest.mark.parametrize(
    "kwargs",
    [
        {"teacher_rollout_prob_final": 1.1},
        {"teacher_rollout_prob_final": -0.1},
        {"teacher_rollout_prob_final": 0.96},
        {"teacher_rollout_decay_start": -1},
        {"teacher_rollout_decay_end": 5000},
    ],
)
def test_invalid_teacher_curriculum(kwargs):
    with pytest.raises(ValueError):
        MixedRolloutDistillation(teacher_rollout_prob=0.95, **kwargs)


def test_terminal_credit_precedes_controller_resampling(monkeypatch):
    algorithm = object.__new__(MixedRolloutDistillation)
    algorithm._teacher_episode_mask = torch.tensor([True, False, True])
    algorithm.teacher_rollout_prob = 0.0
    algorithm._episode_outcomes = None
    algorithm._rollout_outcomes = None
    algorithm.storage = SimpleNamespace(step=0, num_transitions_per_env=2)
    monkeypatch.setattr(
        Distillation, "process_env_step", lambda self, *args: setattr(self.storage, "step", self.storage.step + 1)
    )
    extras = {
        "successes": torch.tensor([True, False, True]),
        "time_outs": torch.tensor([False, True, False]),
        "log": {"Other/value": 3.0},
    }
    algorithm.process_env_step(None, None, torch.tensor([1, 1, 0]), extras)
    assert algorithm._teacher_episode_mask.tolist() == [False, False, True]
    assert "Mix/teacher_cumulative_episodes" not in extras["log"]
    prior = extras["log"]
    algorithm.process_env_step(None, None, torch.tensor([0, 0, 1]), extras)
    log = extras["log"]
    assert float(log["Mix/teacher_cumulative_episodes"]) == 2
    assert float(log["Mix/teacher_cumulative_successes"]) == 2
    assert float(log["Mix/student_cumulative_episodes"]) == 1
    assert float(log["Mix/student_cumulative_timeouts"]) == 1
    assert float(log["Mix/teacher_rollout_success_rate"]) == 1
    assert float(log["Mix/student_rollout_success_rate"]) == 0
    assert algorithm._rollout_outcomes.sum() == 0
    assert "Mix/teacher_cumulative_episodes" not in prior
    assert log["Other/value"] == 3.0
    algorithm.storage.step = 0
    algorithm.process_env_step(None, None, torch.zeros(3), extras)
    algorithm.process_env_step(None, None, torch.zeros(3), extras)
    assert extras["log"]["Mix/teacher_rollout_episodes"] == 0
    assert "Mix/teacher_rollout_success_rate" not in extras["log"]
    assert log["Mix/teacher_cumulative_episodes"] == 2


def _recovery_algorithm(**kwargs):
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from tensordict import TensorDict

    from isaaclab_tasks.contrib.nist.config.agents.recovery_distillation import RecoveryDistillation

    obs = TensorDict({"state": torch.randn(4, 3)}, batch_size=[4])
    groups = {"student": ["state"], "teacher": ["state"]}
    student = MLPModel(
        obs,
        groups,
        "student",
        2,
        hidden_dims=[8],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.1, "std_type": "scalar"},
    )
    teacher = MLPModel(obs, groups, "teacher", 2, hidden_dims=[8])
    storage = RolloutStorage("distillation", 4, 4, obs, [2])
    algorithm = RecoveryDistillation(student, teacher, storage, num_learning_epochs=2, gradient_length=2, **kwargs)
    progress = SimpleNamespace(xy_distance=torch.zeros(4), z_distance=torch.zeros(4), euler_xy_diff=torch.zeros(4))

    class Progress:
        def __init__(self):
            self.__dict__.update(progress.__dict__)

        def __call__(self, *args, **kwargs):
            pass

    algorithm._env = SimpleNamespace(
        event_manager=SimpleNamespace(
            get_term_cfg=lambda name: SimpleNamespace(func=SimpleNamespace(sampled_cells=torch.arange(4)))
        ),
        termination_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=Progress(), params={})),
    )
    return algorithm, obs


def test_recovery_segments_reset_and_assisted_credit():
    algorithm, obs = _recovery_algorithm(recovery_student_steps=1, recovery_teacher_steps=2)
    observed = []
    for step in range(4):
        algorithm.act(obs)
        observed.append(algorithm._teacher_episode_mask.tolist())
        dones = torch.tensor([step == 1, False, False, step == 3])
        extras = {"successes": dones.clone()}
        algorithm.process_env_step(obs, torch.zeros(4), dones, extras)
    assert observed == [[False] * 4, [True] * 4, [False, True, True, True], [True, False, False, False]]
    assert extras["log"]["Mix/assisted_cumulative_successes"] == 2
    assert not any("student_cumulative_success" in k or "teacher_cumulative_success" in k for k in extras["log"])


def test_replay_labels_capacity_balance_and_roundtrip(tmp_path):
    from tensordict import TensorDict

    from isaaclab_tasks.contrib.nist.config.agents.recovery_distillation import _StratifiedReplay

    replay = _StratifiedReplay(3)
    for value in range(5):
        data = TensorDict(
            {
                "state": torch.full((12, 1), float(value)),
                "_target": torch.full((12, 1), float(value + 10)),
                "image": torch.ones(12, 2, 2, 2),
            },
            batch_size=[12],
        )
        strata = torch.tensor([[0, 0, 0]] * 10 + [[1, 0, 0]] * 2)
        replay.add(data, strata, 12)
    assert len(replay) == 6
    assert replay.buckets[(0, 0, 0)]["image"].dtype == torch.float16
    torch.manual_seed(18)
    # Distinct source markers let the sample distribution be checked independently.
    replay.buckets[(0, 0, 0)]["image"].zero_()
    sample = replay.sample(1000, "cpu")
    assert torch.equal(sample["_target"], sample["state"] + 10)
    assert 0.4 < sample["image"].mean() < 0.6
    assert sample["state"].min() >= 3
    algorithm, _ = _recovery_algorithm(replay_fraction=0.5, replay_capacity_per_stratum=3)
    algorithm.replay = replay
    algorithm.save_replay(tmp_path / "replay.pt")
    resumed, _ = _recovery_algorithm(replay_fraction=0.5, replay_capacity_per_stratum=3)
    resumed.load_replay(tmp_path / "replay.pt")
    assert len(resumed.replay) == len(replay)
    for key in replay.buckets:
        assert torch.equal(resumed.replay.buckets[key]["_target"], replay.buckets[key]["_target"])


def test_replay_preserves_update_budget_and_changes_weights(monkeypatch):
    algorithm, obs = _recovery_algorithm(replay_fraction=0.5)
    before = [p.clone() for p in algorithm.student.parameters()]
    updates = []
    step = algorithm.optimizer.step
    monkeypatch.setattr(algorithm.optimizer, "step", lambda: (updates.append(1), step())[-1])
    for _ in range(4):
        algorithm.act(obs)
        algorithm.process_env_step(obs, torch.zeros(4), torch.zeros(4), {"successes": torch.zeros(4)})
    targets = algorithm.storage.privileged_actions.clone()
    metrics = algorithm.update()
    assert len(updates) == 4  # 4 rollout steps * 2 epochs / gradient length 2
    assert torch.equal(targets, algorithm.storage.privileged_actions)
    assert any(not torch.equal(a, b) for a, b in zip(before, algorithm.student.parameters()))
    assert metrics["replay_samples"] > 0 and metrics["pre_update_early_mse"] >= 0
    assert algorithm.storage.step == 0
