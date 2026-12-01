# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain-agnostic reward terms shared across terrain and factory tasks.

- :func:`action_l2_clamped` / :func:`action_rate_l2_clamped` — generic L2
  action penalties with a saturation clamp.
- :func:`success_reward` — reads the assembly state tracked by the
  ``progress_context`` termination term.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CONTROL_COST_TERMS = ("action_l2", "action_rate_l2", "joint_effort")


def action_rate_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the rate of change of the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1).clamp(-5000, 5000)


def action_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action), dim=1).clamp(-5000, 5000)


def success_reward(env: ManagerBasedRLEnv, context: str = "progress_context") -> torch.Tensor:
    return env.termination_manager.get_term_cfg(context).func.is_success.float()


def remaining_control_budget(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the unspent fraction of the failure budget, using the manager's episodic cost sums."""
    manager = env.reward_manager
    budget = -manager.get_term_cfg("failure_reward").weight * env.step_dt
    if budget <= 0:
        raise ValueError("Compensated failure requires a negative failure reward weight.")
    spent = -sum(manager._episode_sums[name] for name in CONTROL_COST_TERMS)
    return (1 - spent / budget).clamp(0, 1)


def unsuccessful_termination(env: ManagerBasedRLEnv, compensate_control_cost: bool = False) -> torch.Tensor:
    """Penalize failed terminals, optionally making their total return independent of episode length.

    Compensation requires gamma=1. This term must follow the three control costs: it caps their
    weighted current-step contributions at the remaining budget before the manager accumulates them.
    Failure, including timeout, pays the unspent remainder; success retains its capped control costs.
    The manager's usual timestep scaling applies to both the costs and the terminal penalty.
    """
    success = env.termination_manager.get_term_cfg("progress_context").func.is_success
    failed = (env.termination_manager.dones & ~success).float()
    if not compensate_control_cost:
        return failed
    manager = env.reward_manager
    budget = -manager.get_term_cfg("failure_reward").weight
    remaining = remaining_control_budget(env) * budget
    indices = [manager.active_terms.index(name) for name in CONTROL_COST_TERMS]
    if max(indices) >= manager.active_terms.index("failure_reward"):
        raise ValueError("Compensated failure must follow all control cost terms.")
    # These columns already include their configured weights, but not the manager's dt scaling.
    costs = -manager._step_reward[:, indices]
    costs.nan_to_num_(nan=budget, posinf=budget, neginf=0).clamp_(0, budget)
    total = costs.sum(dim=1)
    scale = torch.minimum(torch.ones_like(total), remaining / total.clamp_min(1e-12))
    costs *= scale.unsqueeze(-1)
    manager._step_reward[:, indices] = -costs
    return failed * ((remaining - costs.sum(dim=1)) / budget).clamp(0, 1)


def zero_reward_on_solver_reset(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Replace invalid-world rewards after the additive reward terms."""
    from .terminations import solver_reset_required

    env.reward_manager._reward_buf[solver_reset_required(env)] = 0.0
    return torch.zeros_like(env.reward_manager._reward_buf)
