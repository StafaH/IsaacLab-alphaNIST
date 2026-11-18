# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task-owned command caps for the camera-free Factory decision policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn

from .mdp.decision_control import FACTORY_DECISION_ACTION_CAPS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg


class FactoryStateEnv(ManagerBasedRLEnv):
    """Cap executed commands before action histories and rewards observe them.

    PPO retains the requested Gaussian sample and its likelihood. Clipping is out of
    place and local to this task; no global runner or wrapper methods are modified.
    The bounds are in policy units for the task's standard Franka action scales.
    """

    def __init__(self, cfg: ManagerBasedRLEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        """Construct the task and its fixed execution bounds in policy-action units."""
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        self._state_action_caps = torch.tensor(FACTORY_DECISION_ACTION_CAPS, device=self.device)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Execute bounded commands without modifying the caller's requested action tensor."""
        return super().step(action.clamp(-self._state_action_caps, self._state_action_caps))
