# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the MDP2 NIST assembly task that need no simulation."""

import pytest
import torch
import warp as wp
from isaaclab_tasks_experimental.mdp2.nist.resets import BalancedBetaScore, BalancedBetaScoreCfg

from isaaclab_tasks.contrib.nist.utils.sampling import BetaSamplingStrategyCfg, Sampler, SamplerCfg

pytestmark = pytest.mark.kitless


def test_reset_state_draws_match_mdp1_accumulator():
    """Within each assembly, a reset state is drawn as MDP1's accumulator draws it from its shared table: by the Beta
    kernel of its success rate, with the (strategy, assembly) cells fitted to uniform marginals."""
    num_variants, num_strategies, per_cell = 19, 7, 5
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device="cpu").manual_seed(0)
    rates = torch.rand(num_variants, num_strategies, per_cell, generator=generator)
    rates[rates < 0.2] = 0.0  # States never solved
    rates = rates.to(device)

    # MDP1 orders its table by cell, strategy-major, and balances the cells over the whole table.
    table_rates = rates.permute(1, 0, 2).flatten().contiguous()
    cells = torch.arange(num_strategies * num_variants, device=device).repeat_interleave(per_cell)
    beta = BetaSamplingStrategyCfg(target=0.66, kappa=1.0, weight=1.0)
    probabilities = Sampler(SamplerCfg(strategies=[beta], eps=1e-3), table_rates).probabilities()
    mass = probabilities.new_zeros(len(cells) // per_cell).scatter_add_(0, cells, probabilities)
    balanced = mass.view(num_strategies, num_variants).clone()
    for _ in range(4):
        balanced /= balanced.sum(1, keepdim=True) * num_strategies
        balanced /= balanced.sum(0, keepdim=True) * num_variants
    expected = (probabilities * (balanced.flatten() / mass)[cells]).view(num_strategies, num_variants, per_cell)
    expected = expected.transpose(0, 1)
    expected /= expected.sum(dim=(1, 2), keepdim=True)

    # MDP2 groups the worlds by assembly, so each draws among its assembly's states.
    score = BalancedBetaScore(BalancedBetaScoreCfg(target=0.66, kappa=1.0, eps=1e-3, states_per_strategy=per_cell))
    weights = wp.zeros(rates.numel(), dtype=float, device=device)
    score.score({"success_rate": wp.from_torch(rates.flatten().contiguous())}, weights)
    actual = wp.to_torch(weights).view_as(rates)
    actual = actual / actual.sum(dim=(1, 2), keepdim=True)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-9)
