# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import torch
from alpha_nist_tools.report.termination_audit import TerminationAudit, finite_json, summarize


class Manager:
    active_terms = ["success", "abnormal", "assembly_contact_force", "solver_reset_required", "time_out"]

    def __init__(self):
        self.flags = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]], dtype=torch.bool)
        self.terminated = torch.zeros(3, dtype=torch.bool)
        self.time_outs = torch.zeros(3, dtype=torch.bool)

    @property
    def dones(self):
        return self.terminated | self.time_outs

    def get_term(self, name):
        return self.flags[:, self.active_terms.index(name)]

    def compute(self):
        self.terminated.copy_(self.flags[:, :4].any(dim=1))
        self.time_outs.copy_(self.flags[:, 4])
        return self.dones


def test_mask_retains_simultaneous_flags_rewards_and_hard_stop():
    manager = Manager()
    cases = [{"trace": []} for _ in range(3)]
    clock = SimpleNamespace(step=1)
    audit = TerminationAudit(
        manager,
        cases,
        [True] * 3,
        lambda: [{"success": True}, {"success": False}, {"success": False}],
        lambda: clock.step,
    )
    audit.install()
    assert manager.compute().tolist() == [False, True, True]
    assert manager.get_term("abnormal").tolist() == [True, False, False]
    assert cases[0]["first_training_termination"]["reasons"] == ["success", "abnormal"]
    assert audit.hard_stops == {1}
    clock.step = 2
    manager.compute()
    assert cases[0]["first_training_termination"]["step"] == 1
    audit.restore()
    assert manager.compute().all()


def test_training_mode_does_not_suppress_resets():
    manager = Manager()
    audit = TerminationAudit(manager, [{"trace": []}] * 3, [False] * 3, lambda: [{}] * 3, lambda: 1, "training")
    assert audit.compute().all()


def make_case(trace, **extra):
    first = next((row for row in trace if row["reasons"]), None)
    return dict(
        trace=trace,
        variant="gear",
        reset="grasped",
        initial_success=False,
        first_training_termination=first,
        terminal_step=30,
        **extra,
    )


def test_paired_success_recovery_contact_and_sustained_scoring():
    rows = [
        dict(step=i, success=i >= 3, reasons=["abnormal"] if i == 1 else ["success"] if i >= 3 else [])
        for i in range(1, 31)
    ]
    recovered = make_case(rows, first_excessive_contact_step=2)
    brief = make_case(
        [dict(step=i, success=i == 1, reasons=["success", "abnormal"] if i == 1 else []) for i in range(1, 31)]
    )
    invalid = make_case(
        [dict(step=1, success=False, reasons=["solver_reset_required"])], capture_end_reason="solver_reset_required"
    )
    invalid["terminal_step"] = 0
    report = summarize([recovered, brief, invalid], step_dt=0.04, horizon_steps=30)
    total = report["overall"]
    assert total["training_success"] == 1
    assert total["training_success_without_failure"] == 0
    assert total["timeout_any_success"] == 2
    assert total["timeout_sustained_success"] == 1
    assert total["timeout_final_success"] == 1
    assert total["recovered_after_training_failure"] == 1
    assert total["success_before_excessive_contact"] == 1
    assert total["solver_hard_stop"] == 1
    assert finite_json(dict(x=float("nan"), y=[float("inf")])) == dict(x=None, y=[None])
