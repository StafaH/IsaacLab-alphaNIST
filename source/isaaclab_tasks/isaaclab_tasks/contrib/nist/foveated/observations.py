# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Grasp-gated fixation and frozen visual observations for multi-assembly NIST."""

from __future__ import annotations

import torch
from isaaceye.learning.dino import FrozenDino

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationTermCfg
from isaaclab.utils.math import quat_apply_inverse

from isaaclab_tasks.contrib.nist.mdp.assembly_variants import assembly_variant_context


class GraspFixationContext(ManagerTermBase):
    """Track bilateral holding with confirmed acquisition and contact loss.

    A startup event owns the state so it exists during observation initialization.
    Only the termination pass advances it, once per control step, independently
    of camera refreshes. Contacts are filtered to the active movable piece.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.force_threshold = cfg.params["force_threshold"]
        self.confirmation_steps = cfg.params["confirmation_steps"]
        self.grasped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.grasp_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.release_count = torch.zeros_like(self.grasp_count)
        self._never_done = torch.zeros_like(self.grasped)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        force_threshold: float,
        confirmation_steps: int,
    ) -> None:
        self.reset(env_ids)

    def reset(self, env_ids=None) -> dict:
        ids = slice(None) if env_ids is None else env_ids
        self.grasped[ids] = False
        self.grasp_count[ids] = 0
        self.release_count[ids] = 0
        return {}

    def update(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        """Confirm both fingers exceed the target-contact threshold [N]."""
        contacts = []
        for name in ("left_finger_target_contact", "right_finger_target_contact"):
            forces = env.scene[name].data.force_matrix_w.torch
            contacts.append(forces.norm(dim=-1).flatten(1).amax(dim=1) > self.force_threshold)
        holding = contacts[0] & contacts[1]
        self.grasp_count.copy_(torch.where(holding, self.grasp_count + 1, 0).clamp_max(self.confirmation_steps))
        self.release_count.copy_(torch.where(holding, 0, self.release_count + 1).clamp_max(self.confirmation_steps))
        self.grasped |= self.grasp_count >= self.confirmation_steps
        self.grasped &= self.release_count < self.confirmation_steps
        return self._never_done


def grasp_fixation_context(env: ManagerBasedRLEnv) -> GraspFixationContext:
    """Return the shared per-environment holding state."""
    return env.event_manager.get_term_cfg("grasp_fixation").func


def update_grasp_fixation(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Update fixation after physics without terminating any episode."""
    context = grasp_fixation_context(env)
    result = context.update(env)
    env.extras.setdefault("log", {})["Fixation/goal_fraction"] = context.grasped.float().mean()
    return result


def goal_position_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return each active assembly's destination keypoint in world coordinates [m]."""
    return assembly_variant_context(env).apply("fixed_tip", env.scene["fixed_asset"])[0]


def goal_gaze_angles(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return commanded camera tilt/pan [rad] relative to its fixed OpenGL base."""
    return _gaze_angles(env, goal_position_w(env))


def fixation_position_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the assembly goal while holding, otherwise the piece's grasp center [m]."""
    target = assembly_variant_context(env).apply("held_grasp_middle", env.scene["held_asset"])[0]
    return torch.where(grasp_fixation_context(env).grasped[:, None], goal_position_w(env), target)


def grasp_gated_gaze_angles(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return piece/goal camera tilt/pan [rad] using the confirmed holding state."""
    return _gaze_angles(env, fixation_position_w(env))


def _gaze_angles(env: ManagerBasedRLEnv, position_w: torch.Tensor) -> torch.Tensor:
    camera = env.scene["eye"]
    base = torch.tensor(camera.cfg.offset.rot, device=env.device).expand(env.num_envs, -1)
    direction = quat_apply_inverse(base, position_w - camera.get_world_positions())
    # Convert OpenGL right/up/back to the calibrated ROS right/down/forward frame.
    x, y, z = (direction * direction.new_tensor((1, -1, -1))).unbind(-1)
    return torch.stack((-torch.atan2(y, torch.sqrt(x.square() + z.square())), -torch.atan2(x, z)), -1)


class GoalDinoTokens(ManagerTermBase):
    """Rotate the virtual camera before encoding the current retinal image.

    Fixation uses privileged goal geometry, while the motor actor receives only
    the resulting image tokens and the commanded gaze angles. The source-camera
    optical center and calibrated visibility mask stay fixed.
    """

    gaze_angles = staticmethod(goal_gaze_angles)

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.camera = env.scene["eye"]
        self.encoder = (
            FrozenDino(
                reference=cfg.params["reference"],
                checksum=cfg.params["checksum"],
                batch_size=cfg.params["batch_size"],
            )
            .to(env.device)
            .eval()
        )

    def __call__(self, env: ManagerBasedRLEnv, reference: str, checksum: str | None, batch_size: int) -> torch.Tensor:
        self.camera.set_calibrated_angles(self.gaze_angles(env))
        # Also refresh after selective resets, at the same physics timestamp.
        self.camera.update(0.0, force_recompute=True)
        image = self.camera.data.output[self.camera.cfg.data_types[0]]
        return self.encoder(image.torch if hasattr(image, "torch") else image)


class GraspGatedDinoTokens(GoalDinoTokens):
    """Encode the moving piece until grasp confirmation, then the assembly goal."""

    gaze_angles = staticmethod(grasp_gated_gaze_angles)
