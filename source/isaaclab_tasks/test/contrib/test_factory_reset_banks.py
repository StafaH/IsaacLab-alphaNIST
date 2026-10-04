# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contracts for reusable Factory reset banks and guaranteed cell coverage."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab_tasks.contrib.nist.utils.variant_event_combinators import variant_reset_accumulator


def _accumulator():
    accumulator = variant_reset_accumulator.__new__(variant_reset_accumulator)
    accumulator.cfg = SimpleNamespace(params={"reset_bank_seed": 17})
    accumulator.reset_assets = ["robot", "held"]
    accumulator.state_tag_names = ["near", "assembled"]
    accumulator.variant_names = ("rod", "peg")
    accumulator._num_cells = 4
    accumulator.state_data = torch.arange(12, dtype=torch.float32).view(6, 2)
    accumulator.state_cell_indices = torch.tensor([0, 0, 1, 2, 3, 3])
    env = SimpleNamespace(
        device="cpu",
        scene=SimpleNamespace(
            _articulations={"robot": SimpleNamespace(joint_names=["joint_a"])},
            _rigid_objects={"held": SimpleNamespace(num_mesh_variants=2)},
        ),
    )
    return accumulator, env


def test_reset_bank_round_trip_and_layout_validation(tmp_path):
    accumulator, env = _accumulator()
    expected_states = accumulator.state_data.clone()
    accumulator.save_reset_bank(env, str(tmp_path / "bank_{rank}.pt"))
    accumulator.state_data.zero_()
    accumulator.load_reset_bank(env, str(tmp_path / "bank_{rank}.pt"))
    torch.testing.assert_close(accumulator.state_data, expected_states)
    env.scene._articulations["robot"].joint_names = ["different_joint"]
    with pytest.raises(ValueError, match="layout or labels"):
        accumulator.load_reset_bank(env, str(tmp_path / "bank_{rank}.pt"))


@pytest.mark.parametrize("mixture", [0.1, 0.3, 1.0])
def test_uniform_cell_mixture_guarantees_joint_cell_coverage(mixture):
    accumulator, _ = _accumulator()
    accumulator.cell_probabilities = torch.empty(2, 2)
    base = torch.tensor([0.49, 0.49, 0.001, 0.001, 0.009, 0.009])
    accumulator._sampler = SimpleNamespace(
        probabilities=lambda: base.clone(),
        sample=lambda probs, count: torch.multinomial(probs, count, replacement=True),
    )
    accumulator._uniform_cell_mix = 0.0
    adaptive, _ = accumulator._sample_marginally_balanced(1)
    accumulator._uniform_cell_mix = mixture
    probabilities, _ = accumulator._sample_marginally_balanced(1)
    expected_uniform = torch.tensor([1 / 8, 1 / 8, 1 / 4, 1 / 4, 1 / 8, 1 / 8])
    torch.testing.assert_close(probabilities, (1 - mixture) * adaptive + mixture * expected_uniform)
    cell_mass = torch.zeros(4).scatter_add_(0, accumulator.state_cell_indices, probabilities)
    assert torch.all(cell_mass >= mixture / 4 - 1e-7)
    torch.testing.assert_close(accumulator.cell_probabilities.flatten(), cell_mass)
    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))


def test_reset_bank_rejects_reordered_state_assets(tmp_path):
    accumulator, env = _accumulator()
    accumulator.reset_assets.append("other")
    held = env.scene._rigid_objects["held"]
    other = SimpleNamespace(num_mesh_variants=2)
    env.scene._rigid_objects["other"] = other
    path = str(tmp_path / "bank.pt")
    accumulator.save_reset_bank(env, path)
    env.scene._rigid_objects = {"other": other, "held": held}
    with pytest.raises(ValueError, match="layout or labels"):
        accumulator.load_reset_bank(env, path)


@pytest.mark.parametrize("mixture", [0.0, 0.3, 1.0])
def test_joint_cell_balance_preserves_requested_reset_diet(mixture):
    accumulator, _ = _accumulator()
    accumulator.cell_probabilities = torch.empty(2, 2)
    accumulator._joint_cell_balance = True
    accumulator._reset_label_weights = {"near": 0.9, "assembled": 0.1}
    accumulator._uniform_cell_mix = mixture
    accumulator._sampler = SimpleNamespace(
        probabilities=lambda: torch.tensor([0.4, 0.1, 0.001, 0.2, 0.25, 0.049]),
        sample=lambda probs, count: torch.multinomial(probs, count, replacement=True),
    )
    probabilities, _ = accumulator._sample_marginally_balanced(1)
    torch.testing.assert_close(accumulator.cell_probabilities, torch.tensor([[0.45, 0.45], [0.05, 0.05]]))
    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
    if mixture == 1.0:
        torch.testing.assert_close(probabilities, torch.tensor([0.225, 0.225, 0.45, 0.05, 0.025, 0.025]))
