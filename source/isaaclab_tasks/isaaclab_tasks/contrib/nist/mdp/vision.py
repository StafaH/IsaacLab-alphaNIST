# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Image preprocessing and visual observations for AlphaNIST."""

from __future__ import annotations

import torch
from isaaceye.learning.dino import FrozenDino

from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.images import sensor_key_for_gt_type
from isaaclab.utils.math import quat_apply_inverse

from .assembly_variants import assembly_variant_context
from .grasp import grasp_fixation_context


def _token_dtype(cfg: ObservationTermCfg) -> torch.dtype:
    """Resolve the observation precision before RSL-RL allocates rollout storage."""
    name = cfg.params.get("token_dtype", "bfloat16")
    if name not in ("bfloat16", "float32"):
        raise ValueError("DINO token_dtype must be 'bfloat16' or 'float32'.")
    return getattr(torch, name)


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
        self.token_dtype = _token_dtype(cfg)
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
        if torch.device(env.device).type == "cuda":
            self.encoder.backbone.compile(fullgraph=True, options={"emulate_precision_casts": True})

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        reference: str,
        checksum: str | None,
        batch_size: int,
        token_dtype: str = "bfloat16",
    ) -> torch.Tensor:
        self.camera.set_calibrated_angles(self.gaze_angles(env))
        # Also refresh after selective resets, at the same physics timestamp.
        self.camera.update(0.0, force_recompute=True)
        image = self.camera.data.output[self.camera.cfg.data_types[0]]
        return self.encoder(image.torch if hasattr(image, "torch") else image).to(self.token_dtype)


class GraspGatedDinoTokens(GoalDinoTokens):
    """Encode the moving piece until grasp confirmation, then the assembly goal."""

    gaze_angles = staticmethod(grasp_gated_gaze_angles)


class UniformFrozenDino(FrozenDino):
    """Apply the shared DINO weights to a rectangular, whole-patch raster."""

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("Uniform DINO expects upright uint8 RGB images in BHWC order.")
        if images.shape[1:] == (128, 128, 3):
            return super().forward(images)
        height, width = images.shape[1:3]
        patch_size = self.backbone.config.patch_size
        if height < patch_size or width < patch_size or height % patch_size or width % patch_size:
            raise ValueError(f"Uniform DINO raster {width} by {height} must contain whole {patch_size}-pixel patches.")
        # As in the fovi-dex dense baseline, the native DINO backbone derives
        # spatial positions from the two image dimensions.
        outputs = []
        for chunk in images.split(self.batch_size):
            pixels = (chunk.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
            with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.device.type == "cuda"):
                tokens = self.backbone(pixel_values=pixels)
            outputs.append(tokens.float())
        return torch.cat(outputs)


class UniformDinoTokens(ManagerTermBase):
    """Share one frozen encoder across views, keeping scene-then-wrist token order."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.token_dtype = _token_dtype(cfg)
        self.cameras = [env.scene[name] for name in cfg.params["camera_names"]]
        self.encoder = (
            UniformFrozenDino(**{key: cfg.params[key] for key in ("reference", "checksum", "batch_size")})
            .to(env.device)
            .eval()
        )
        if torch.device(env.device).type == "cuda":
            self.encoder.backbone.compile(fullgraph=True, options={"emulate_precision_casts": True})

    def __call__(
        self,
        env,
        reference: str,
        checksum: str | None,
        batch_size: int,
        camera_names: tuple,
        token_dtype: str = "bfloat16",
    ):
        # Force a capture after selective resets at the same physics timestamp.
        # Body-attached Camera poses are resolved by the native sensor backend.
        tokens = []
        for camera in self.cameras:
            camera.update(0.0, force_recompute=True)
            outputs = camera.data.output
            key = sensor_key_for_gt_type("rgb", frozenset(outputs))
            image = outputs[key]
            images = image.torch if hasattr(image, "torch") else image
            tokens.append(self.encoder(images[..., :3]).to(self.token_dtype))
        return torch.cat(tokens, dim=1)


def preprocess_factory_depth(depth: torch.Tensor, near: float = 0.05, far: float = 2.0) -> torch.Tensor:
    """Normalize camera-plane depth in meters, replacing invalid pixels with zero.

    Args:
        depth: Camera image with shape ``[N, H, W, 1]``.
        near: Nearest accepted depth in meters, inclusive.
        far: Farthest accepted depth in meters, inclusive; also the normalization scale.

    Returns:
        One depth channel with the original shape, dtype and device. No validity channel is appended.
    """
    if depth.ndim != 4 or depth.shape[-1] != 1:
        raise ValueError(f"Expected depth with shape [N, H, W, 1], received {tuple(depth.shape)}.")
    if not 0.0 < near < far < float("inf"):
        raise ValueError("Depth limits must satisfy 0 < near < far < infinity.")
    valid = torch.isfinite(depth) & (depth >= near) & (depth <= far)
    return torch.where(valid, depth / far, 0.0)


def factory_depth_image(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, near: float = 0.05, far: float = 2.0
) -> torch.Tensor:
    """Read one camera's depth and return normalized ``[N, H, W, 1]`` images."""
    depth = env.scene.sensors[sensor_cfg.name].data.output["depth"]
    if not isinstance(depth, torch.Tensor):
        depth = depth.torch
    return preprocess_factory_depth(depth, near=near, far=far)
