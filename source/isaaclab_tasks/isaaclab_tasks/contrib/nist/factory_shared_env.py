# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based Factory environment with pre-manager caps and validated bank selection."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn

from .factory_shared_env_cfg import FACTORY_SHARED_RESET_PHASES, FactorySharedSymmetryEnvCfg


def configure_factory_shared_bank(cfg: FactorySharedSymmetryEnvCfg, rank: int) -> None:
    """Select a rank's frozen bank and verify its manifest before simulator initialization.

    Args:
        cfg: Task configuration with bank root, filenames and ranks per source bank.
        rank: Global distributed rank, starting at zero.
    """
    if cfg.reset_bank_ranks_per_file < 1 or rank < 0:
        raise ValueError("Bank ranks per file must be positive and the global rank must be nonnegative.")
    if cfg.reset_bank_root is None:
        return
    root = Path(cfg.reset_bank_root) / f"rank_{rank // cfg.reset_bank_ranks_per_file:02d}"
    metadata = json.loads((root / cfg.reset_bank_manifest).read_text())
    variants = cfg.events.assembly_variants.params["variant_names"]
    bank_variants = metadata.get("variants", metadata.get("assets"))
    # Augmentation manifests contain hashes and counts; the bank loader validates their embedded labels/layout.
    if (bank_variants is not None and bank_variants != list(variants)) or (
        "phases" in metadata and metadata["phases"] != list(FACTORY_SHARED_RESET_PHASES)
    ):
        raise ValueError(f"Reset bank assets or phase order does not match the task: {root}")
    source = root / cfg.reset_bank_filename
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != metadata["train"]["sha256"]:
        raise ValueError(f"Reset bank checksum does not match its manifest: {source}")
    cfg.events.reset_strategies.params.update(reset_bank_path=str(source), state_table_size=metadata["train"]["count"])


class FactorySharedEnv(ManagerBasedRLEnv):
    """Apply caps before histories and rewards observe actions, preserving Gaussian PPO likelihoods.

    The PPO runner retains the requested actions. Only the executed commands are clipped,
    matching the historical wrapper without modifying global wrapper methods.
    """

    cfg: FactorySharedSymmetryEnvCfg

    def __init__(self, cfg: FactorySharedSymmetryEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        """Validate the selected bank and construct the managed scene.

        Args:
            cfg: Environment, bank and action-cap configuration.
            render_mode: Gym render mode forwarded to the base environment.
            **kwargs: Additional base-environment constructor arguments.
        """
        configure_factory_shared_bank(cfg, int(os.environ.get("RANK", "0")))
        if cfg.action_caps is not None and (
            len(cfg.action_caps) != 8 or any(cap <= 0.0 or not math.isfinite(cap) for cap in cfg.action_caps)
        ):
            raise ValueError("Factory action caps must contain eight finite, positive bounds in policy units.")
        super().__init__(cfg, render_mode, **kwargs)
        self._factory_action_caps = (
            torch.tensor(cfg.action_caps, device=self.device) if cfg.action_caps is not None else None
        )

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Clip requested policy actions before the managers record and execute them."""
        if self._factory_action_caps is not None:
            action = action.clamp(-self._factory_action_caps, self._factory_action_caps)
        return super().step(action)
