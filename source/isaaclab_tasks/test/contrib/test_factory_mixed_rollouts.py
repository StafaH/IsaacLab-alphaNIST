# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminal outcome attribution for mixed Factory distillation episodes."""

from types import SimpleNamespace

import torch
from rsl_rl.algorithms import Distillation

from isaaclab_tasks.contrib.nist.config.agents.mixed_rollout_distillation import MixedRolloutDistillation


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
