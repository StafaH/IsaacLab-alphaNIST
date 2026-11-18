# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO diagnostics for the state-only NIST reach experiments."""

import sys
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict


class ReachPPO(PPO):
    """Keep PPO updates unchanged and measure post-update policy drift."""

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Collect newly completed episode errors for histogram logging."""
        super().process_env_step(obs, rewards, dones, extras)
        wandb = sys.modules.get("wandb")
        if wandb is not None and wandb.run is not None and not getattr(self, "_config_uploaded", False):
            for name in ("env.yaml", "agent.yaml"):
                log_dir = Path(wandb.config["log_dir"])
                path = log_dir / "params" / name
                if path.is_file():
                    wandb.save(str(path), base_path=str(log_dir), policy="now")
            self._config_uploaded = True
        if not hasattr(self, "_terminal_samples"):
            self._terminal_samples: list[torch.Tensor] = []
        if "reach_terminal" in extras:
            self._terminal_samples.append(extras["reach_terminal"].detach().cpu())

    def update(self) -> dict[str, float]:
        """Return PPO losses plus KL and per-joint exploration diagnostics."""
        count = self.storage.num_envs * self.storage.num_transitions_per_env
        stride = max(1, count // 2048)
        observations = self.storage.observations.flatten(0, 1)[::stride][:2048].clone()
        previous = tuple(p.flatten(0, 1)[::stride][:2048].clone() for p in self.storage.distribution_params)
        losses = super().update()
        with torch.no_grad():
            self.actor.distribution.update(self.actor.mlp(self.actor.get_latent(observations)))
            current = self.actor.output_distribution_params
            losses["post_update_kl"] = self.actor.get_kl_divergence(previous, current).mean().item()
            losses["desired_kl"] = float(self.desired_kl or 0.0)
            for joint, std in enumerate(self.actor.output_std.mean(dim=0), start=1):
                losses[f"action_std_joint{joint}"] = std.item()
        self._diagnostic_updates = getattr(self, "_diagnostic_updates", 0) + 1
        if self._diagnostic_updates % 10 == 0 and getattr(self, "_terminal_samples", []):
            values = torch.cat(self._terminal_samples).numpy()
            # W&B is optional and is loaded by its log writer before collection.
            wandb = sys.modules.get("wandb")
            if wandb is not None and wandb.run is not None:
                wandb.log(
                    {
                        "terminal/position_histogram_m": wandb.Histogram(values[:, 0]),
                        "terminal/rotation_histogram_rad": wandb.Histogram(values[:, 1]),
                        "terminal/histogram_episode_count": len(values),
                    },
                    commit=False,
                )
            self._terminal_samples.clear()
        return losses
