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
