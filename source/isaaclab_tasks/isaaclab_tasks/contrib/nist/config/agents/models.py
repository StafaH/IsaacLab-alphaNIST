# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL models shared by Factory task compositions."""

from __future__ import annotations

import copy
import math
from dataclasses import MISSING
from typing import Any, Literal

import torch
import torch.nn as nn
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable, resolve_nn_activation
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from .encoder_training import encode_training_chunks, validate_encoder_training


@configclass
class SimBaModelCfg:
    """SimBa model with optional encoders keyed by observation group."""

    @configclass
    class EncoderCfg:
        class_name: str = MISSING
        output_dim: int = MISSING

    @configclass
    class MLPEncoderCfg(EncoderCfg):
        class_name: str = "isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder"
        hidden_dims: list[int] = MISSING
        activation: str = MISSING
        last_activation: str | None = None

    @configclass
    class PointSetEncoderCfg(EncoderCfg):
        class_name: str = "isaaclab_tasks.contrib.nist.config.agents.models:PointSetEncoder"
        output_dim: int = 128
        point_counts: tuple[int, int, int] = (256, 256, 256)
        training_chunk_size: int | None = None
        compile_training: bool = False

    @configclass
    class SymmetryPoseEncoderCfg(EncoderCfg):
        class_name: str = "isaaclab_tasks.contrib.nist.config.agents.models:SymmetryPoseEncoder"
        output_dim: int = 128
        training_chunk_size: int | None = None
        compile_training: bool = False

    @configclass
    class DepthEncoderCfg(EncoderCfg):
        class_name: str = "isaaclab_tasks.contrib.nist.config.agents.models:DepthEncoder"
        output_dim: int = 128
        pooling: Literal["avg", "spatial_softmax"] = "avg"

    @configclass
    class DepthHistoryEncoderCfg(DepthEncoderCfg):
        class_name: str = "isaaclab_tasks.contrib.nist.config.agents.models:DepthHistoryEncoder"
        checkpoint_frames: bool = False

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.models:SimBaModel"
    hidden_dim: int = MISSING
    num_blocks: int = 2
    expansion_factor: int = 4
    activation: str = "relu"
    norm: bool = True
    obs_normalization: bool = False
    encoder_normalization: bool = False
    encoder_cfg: dict[str, EncoderCfg] | None = None
    distribution_cfg: RslRlMLPModelCfg.DistributionCfg | None = None


class MLPEncoder(nn.Module):
    """Flatten an observation group and encode it with an MLP."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int],
        activation: str = "elu",
        last_activation: str | None = None,
    ) -> None:
        super().__init__()
        if not input_shape:
            raise ValueError("MLPEncoder requires a non-empty input shape.")
        self.feature_rank = len(input_shape)
        self.output_dim = output_dim
        self.mlp = MLP(math.prod(input_shape), output_dim, hidden_dims, activation, last_activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x.flatten(start_dim=-self.feature_rank))


class PointSetEncoder(nn.Module):
    """Encode fixed/held/robot point sets without point identities.

    Coordinates stay in the robot base frame [m]. No per-slot normalization,
    independent centering, or learned alignment is applied.
    An optional fourth channel marks valid points; empty groups pool to zero.
    """

    def __init__(
        self,
        input_shape: tuple[int, ...],
        output_dim: int = 128,
        point_counts: tuple[int, int, int] = (256, 256, 256),
        training_chunk_size: int | None = None,
        compile_training: bool = False,
    ) -> None:
        """Create a point encoder with optional checkpointed training execution.

        Args:
            input_shape: Point count and coordinate/validity channel dimensions.
            output_dim: Number of encoded features.
            point_counts: Fixed, held, and robot point counts.
            training_chunk_size: Maximum observations per training chunk, or None
                for the original eager execution.
            compile_training: Compile CUDA training chunks without changing
                precision; CPU execution and inference remain eager.
        """
        super().__init__()
        validate_encoder_training(training_chunk_size, compile_training)
        if (
            len(point_counts) != 3
            or len(input_shape) != 2
            or input_shape[0] != sum(point_counts)
            or input_shape[1] not in (3, 4)
            or min(point_counts) < 1
        ):
            raise ValueError("PointSetEncoder expects (sum(point_counts), 3 or 4) and positive counts.")
        self.output_dim = output_dim
        self.point_counts = point_counts
        self.training_chunk_size = training_chunk_size
        self.compile_training = compile_training
        self.points = nn.Sequential(nn.Linear(3, 32), nn.ELU(), nn.Linear(32, 64), nn.ELU())
        self.projection = nn.Linear(3 * 64, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_scripting():
            if self.training and torch.is_grad_enabled() and self.training_chunk_size is not None:
                return self._forward_training(x)
        return self._encode(x)

    @torch.jit.unused
    def _forward_training(self, x: torch.Tensor) -> torch.Tensor:
        return encode_training_chunks(self, x, PointSetEncoder._encode, self.training_chunk_size, self.compile_training)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == 3:
            features = self.points(x)
            groups = features.split(self.point_counts, dim=-2)
            return self.projection(torch.cat([group.amax(dim=-2) for group in groups], dim=-1))
        mask = x[..., 3:4] > 0
        features = self.points(torch.where(mask, x[..., :3], 0.0)).masked_fill(~mask, -torch.inf)
        groups = features.split(self.point_counts, dim=-2)
        masks = mask.split(self.point_counts, dim=-2)
        pooled = [torch.where(valid.any(dim=-2), group.amax(dim=-2), 0.0) for group, valid in zip(groups, masks)]
        return self.projection(torch.cat(pooled, dim=-1))


class SymmetryPoseEncoder(nn.Module):
    """Encode masked unordered pose candidates independently at each history step."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        output_dim: int = 128,
        training_chunk_size: int | None = None,
        compile_training: bool = False,
    ) -> None:
        """Create a pose encoder with optional checkpointed training execution.

        Args:
            input_shape: History, candidate, and pose/mask channel dimensions.
            output_dim: Number of encoded features.
            training_chunk_size: Maximum observations per training chunk, or None
                for the original eager execution.
            compile_training: Compile CUDA training chunks without changing
                precision; CPU execution and inference remain eager.
        """
        super().__init__()
        validate_encoder_training(training_chunk_size, compile_training)
        if len(input_shape) < 2 or input_shape[-1] != 10:
            raise ValueError("SymmetryPoseEncoder expects (..., candidates, 10).")
        self.output_dim = output_dim
        self.feature_rank = len(input_shape)
        self.training_chunk_size = training_chunk_size
        self.compile_training = compile_training
        self.candidates = nn.Sequential(nn.Linear(9, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU())
        self.projection = nn.Linear(math.prod(input_shape[:-2]) * 64, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_scripting():
            if self.training and torch.is_grad_enabled() and self.training_chunk_size is not None:
                return self._forward_training(x)
        return self._encode(x)

    @torch.jit.unused
    def _forward_training(self, x: torch.Tensor) -> torch.Tensor:
        return encode_training_chunks(
            self, x, SymmetryPoseEncoder._encode, self.training_chunk_size, self.compile_training
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        mask = x[..., 9:10]
        features = self.candidates(x[..., :9])
        pooled = (features * mask).sum(dim=-2) / mask.sum(dim=-2).clamp_min(1.0)
        return self.projection(pooled.flatten(start_dim=x.ndim - self.feature_rank))


class SpatialSoftmax2d(nn.Module):
    """Reduce each feature map to its expected normalized image coordinates."""

    def __init__(self, num_channels: int, height: int, width: int) -> None:
        """Create a spatial softmax over a fixed feature-map size.

        Args:
            num_channels: Number of feature channels.
            height: Feature-map height.
            width: Feature-map width.
        """
        super().__init__()
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height) if height > 1 else torch.zeros(1),
            torch.linspace(-1.0, 1.0, width) if width > 1 else torch.zeros(1),
            indexing="ij",
        )
        self._position_shape = (height, width)
        self.register_buffer("pos_x", x.reshape(1, 1, -1), persistent=False)
        self.register_buffer("pos_y", y.reshape(1, 1, -1), persistent=False)
        self.log_temperature = nn.Parameter(torch.zeros(1, num_channels, 1))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        # Older checkpoints saved these deterministic grids, which vary with image resolution.
        state_dict.pop(prefix + "pos_x", None)
        state_dict.pop(prefix + "pos_y", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return per-channel ``(x, y)`` coordinates from features shaped ``[N, C, H, W]``."""
        logits = features.flatten(start_dim=2) / self.log_temperature.exp().clamp_min(1.0e-3)
        weights = logits.softmax(dim=-1)
        if features.shape[-2:] == self._position_shape:
            pos_x, pos_y = self.pos_x, self.pos_y
        else:
            y, x = torch.meshgrid(
                torch.linspace(-1.0, 1.0, features.shape[-2], device=features.device, dtype=features.dtype)
                if features.shape[-2] > 1
                else torch.zeros(1, device=features.device, dtype=features.dtype),
                torch.linspace(-1.0, 1.0, features.shape[-1], device=features.device, dtype=features.dtype)
                if features.shape[-1] > 1
                else torch.zeros(1, device=features.device, dtype=features.dtype),
                indexing="ij",
            )
            pos_x, pos_y = x.reshape(1, 1, -1), y.reshape(1, 1, -1)
        return torch.cat(((weights * pos_x).sum(dim=-1), (weights * pos_y).sum(dim=-1)), dim=-1)


class DepthEncoder(nn.Module):
    """Encode normalized depth and validity images with average or spatial-softmax pooling."""

    def __init__(
        self, input_shape: tuple[int, ...], output_dim: int = 128, pooling: Literal["avg", "spatial_softmax"] = "avg"
    ) -> None:
        super().__init__()
        if len(input_shape) != 3 or input_shape[-1] != 2:
            raise ValueError(f"DepthEncoder expects [H, W, 2], received {input_shape}.")
        if pooling == "avg":
            reduction = nn.AdaptiveAvgPool2d((4, 4))
            reduced_dim = 64 * 4 * 4
        elif pooling == "spatial_softmax":
            reduction = SpatialSoftmax2d(64, math.ceil(input_shape[0] / 8), math.ceil(input_shape[1] / 8))
            reduced_dim = 64 * 2
        else:
            raise ValueError(f"Unknown depth encoder pooling: {pooling}.")
        self.output_dim = output_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            reduction,
            nn.Flatten() if pooling == "avg" else nn.Identity(),
            nn.Linear(reduced_dim, output_dim),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cnn(x.permute(0, 3, 1, 2).contiguous())


class DepthHistoryEncoder(nn.Module):
    """Encode oldest-to-newest depth frames with shared weights and ordered feature fusion.

    Inputs have shape ``(N, T, H, W, 2)`` with normalized depth and validity channels.
    History is supplied by the observation manager; this module has no persistent state.
    """

    def __init__(
        self,
        input_shape: tuple[int, ...],
        output_dim: int = 128,
        pooling: Literal["avg", "spatial_softmax"] = "avg",
        checkpoint_frames: bool = False,
    ) -> None:
        super().__init__()
        if len(input_shape) != 4 or input_shape[0] < 1 or input_shape[-1] != 2:
            raise ValueError(f"DepthHistoryEncoder expects [T, H, W, 2], received {input_shape}.")
        self.output_dim = output_dim
        self.checkpoint_frames = checkpoint_frames
        self.frame_encoder = DepthEncoder(input_shape[1:], output_dim, pooling)
        self.fusion = nn.Sequential(nn.Linear(input_shape[0] * output_dim, output_dim), nn.ELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse ordered frame features, propagating gradients through every frame."""
        # Encode one time slice at a time to bound transient convolution workspace.
        features = []
        for frame in x.unbind(dim=1):
            if not torch.jit.is_scripting() and self.checkpoint_frames and torch.is_grad_enabled():
                features.append(self._checkpoint_frame(frame))
            else:
                features.append(self.frame_encoder(frame))
        return self.fusion(torch.cat(features, dim=-1))

    @torch.jit.unused
    def _checkpoint_frame(self, frame: torch.Tensor) -> torch.Tensor:
        return checkpoint(self.frame_encoder, frame, use_reentrant=False)


class SimBaBlock(nn.Module):
    """Pre-normalized residual block used by SimBa."""

    def __init__(self, hidden_dim: int, expansion_factor: int, activation: str, norm: bool) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(hidden_dim) if norm else nn.Identity()
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, expansion_factor * hidden_dim),
            resolve_nn_activation(activation),
            nn.Linear(expansion_factor * hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(self.pre_norm(x))


class SimBaNetwork(nn.Sequential):
    """Residual MLP backbone from SimBa, with optional structured distribution outputs."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int | tuple[int, ...] | list[int],
        hidden_dim: int,
        num_blocks: int = 2,
        expansion_factor: int = 4,
        activation: str = "relu",
        norm: bool = True,
    ) -> None:
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim)]
        layers.extend(SimBaBlock(hidden_dim, expansion_factor, activation, norm) for _ in range(num_blocks))
        layers.append(nn.LayerNorm(hidden_dim) if norm else nn.Identity())
        if isinstance(output_dim, int):
            layers.append(nn.Linear(hidden_dim, output_dim))
        else:
            layers.extend((nn.Linear(hidden_dim, math.prod(output_dim)), nn.Unflatten(-1, output_dim)))
        super().__init__(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                fan_in = nn.init._calculate_correct_fan(module.weight, "fan_in")
                nn.init.uniform_(module.weight, -1.0 / math.sqrt(fan_in), 1.0 / math.sqrt(fan_in))
                nn.init.zeros_(module.bias)


class SimBaModel(MLPModel):
    """Compose observation-group encoders with a SimBa policy or value head.

    Encoder classes receive ``input_shape`` plus their configuration fields and must return a tensor whose last
    dimension is ``output_dim``. Groups without an encoder pass directly into the SimBa head.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        expansion_factor: int = 4,
        activation: str = "relu",
        norm: bool = True,
        obs_normalization: bool = False,
        encoder_normalization: bool = False,
        distribution_cfg: dict | None = None,
        encoder_cfg: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self._encoder_cfg = {group: dict(group_cfg) for group, group_cfg in (encoder_cfg or {}).items()}
        self._encoder_output_dims = {
            group: int(group_cfg["output_dim"]) for group, group_cfg in self._encoder_cfg.items()
        }
        self.obs_groups, self.obs_dim = self._get_obs_dim(obs, obs_groups, obs_set)

        self.obs_normalization = obs_normalization
        self.obs_normalizer = (
            EmpiricalNormalization(self.obs_dim) if obs_normalization and self.obs_dim else nn.Identity()
        )

        encoders: dict[str, nn.Module] = {}
        for group in self.encoded_obs_groups:
            group_cfg = dict(self._encoder_cfg[group])
            encoder_class = resolve_callable(group_cfg.pop("class_name"))
            encoder = encoder_class(input_shape=self.encoder_input_shapes[group], **group_cfg)
            if not isinstance(encoder, nn.Module):
                raise TypeError(f"Encoder for observation group {group!r} must be a torch module.")
            encoders[group] = encoder
        self.encoders = nn.ModuleDict(encoders)

        self.encoder_normalization = encoder_normalization
        self.encoder_normalizers = nn.ModuleDict(
            {
                group: EmpiricalNormalization(self.encoder_input_shapes[group])
                if encoder_normalization
                else nn.Identity()
                for group in self.encoded_obs_groups
            }
        )

        if distribution_cfg is not None:
            distribution_cfg = dict(distribution_cfg)
            distribution_class: type[Distribution] = resolve_callable(distribution_cfg.pop("class_name"))  # type: ignore
            self.distribution: Distribution | None = distribution_class(output_dim, **distribution_cfg)
            head_output_dim = self.distribution.input_dim
        else:
            self.distribution = None
            head_output_dim = output_dim

        self.mlp = SimBaNetwork(
            self._get_latent_dim(),
            head_output_dim,
            hidden_dim,
            num_blocks,
            expansion_factor,
            activation,
            norm,
        )
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Concatenate normalized passthrough observations and encoded observations."""
        parts = []
        if self.obs_groups:
            parts.append(self.obs_normalizer(torch.cat([obs[group] for group in self.obs_groups], dim=-1)))
        parts.extend(
            self.encoders[group](self.encoder_normalizers[group](obs[group])) for group in self.encoded_obs_groups
        )
        if not parts:
            raise RuntimeError("SimBaModel requires at least one observation group.")
        return torch.cat(parts, dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update passthrough and encoder-input normalization statistics."""
        if self.obs_normalization and self.obs_groups:
            self.obs_normalizer.update(torch.cat([obs[group] for group in self.obs_groups], dim=-1))  # type: ignore
        if self.encoder_normalization:
            for group in self.encoded_obs_groups:
                self.encoder_normalizers[group].update(obs[group])  # type: ignore

    def accumulate_normalization(self, obs: TensorDict) -> None:
        """Accumulate normalization statistics without changing the active frame."""
        if self.obs_normalization and self.obs_groups:
            self.obs_normalizer.accumulate(torch.cat([obs[group] for group in self.obs_groups], dim=-1))  # type: ignore
        if self.encoder_normalization:
            for group in self.encoded_obs_groups:
                self.encoder_normalizers[group].accumulate(obs[group])  # type: ignore

    def as_jit(self) -> nn.Module:
        """Return a TorchScript-compatible inference model."""
        if not self.encoded_obs_groups:
            return super().as_jit()
        if len(self.encoded_obs_groups) in (2, 3):
            return _TorchMultiEncoderSimBaModel(self)
        return _TorchSimBaModel(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return an ONNX-compatible inference model."""
        if not self.encoded_obs_groups:
            return super().as_onnx(verbose)
        if len(self.encoded_obs_groups) in (2, 3):
            return _OnnxMultiEncoderSimBaModel(self, verbose)
        return _OnnxSimBaModel(self, verbose)

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        active_groups = obs_groups[obs_set]
        missing = set(self._encoder_cfg).difference(active_groups)
        if missing:
            raise ValueError(f"Encoder groups are not present in observation set {obs_set!r}: {sorted(missing)}")

        passthrough_groups = []
        passthrough_dim = 0
        self.encoded_obs_groups: list[str] = []
        self.encoder_input_shapes: dict[str, tuple[int, ...]] = {}
        for group in active_groups:
            shape = obs[group].shape
            if group in self._encoder_cfg:
                self.encoded_obs_groups.append(group)
                self.encoder_input_shapes[group] = tuple(int(dim) for dim in shape[1:])
            else:
                if len(shape) != 2:
                    raise ValueError(f"Observation group {group!r} must have an encoder or be flattened.")
                passthrough_groups.append(group)
                passthrough_dim += int(shape[-1])
        return passthrough_groups, passthrough_dim

    def _get_latent_dim(self) -> int:
        return self.obs_dim + sum(self._encoder_output_dims[group] for group in self.encoded_obs_groups)


class _TorchSimBaModel(nn.Module):
    def __init__(self, model: SimBaModel) -> None:
        super().__init__()
        if len(model.encoded_obs_groups) != 1:
            raise NotImplementedError("SimBa export currently requires exactly one encoded observation group.")
        group = model.encoded_obs_groups[0]
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.encoder_normalizer = copy.deepcopy(model.encoder_normalizers[group])
        self.encoder = copy.deepcopy(model.encoders[group])
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module() if model.distribution is not None else nn.Identity()
        )

    def forward(self, state: torch.Tensor, encoded_obs: torch.Tensor) -> torch.Tensor:
        """Run deterministic inference from passthrough and encoded observations."""
        latent = torch.cat((self.obs_normalizer(state), self.encoder(self.encoder_normalizer(encoded_obs))), dim=-1)
        return self.deterministic_output(self.mlp(latent))

    @torch.jit.export
    def reset(self) -> None:
        """Reset recurrent state (no-op for this feed-forward model)."""
        pass


class _OnnxSimBaModel(_TorchSimBaModel):
    def __init__(self, model: SimBaModel, verbose: bool) -> None:
        super().__init__(model)
        group = model.encoded_obs_groups[0]
        self.verbose = verbose
        self.state_dim = model.obs_dim
        self.encoded_input_shape = model.encoder_input_shapes[group]
        self.encoded_obs_group = group

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return representative passthrough and encoded inputs."""
        return torch.zeros(1, self.state_dim), torch.zeros(1, *self.encoded_input_shape)

    @property
    def input_names(self) -> list[str]:
        """Names of the ONNX inputs."""
        return ["obs", self.encoded_obs_group]

    @property
    def output_names(self) -> list[str]:
        """Names of the ONNX outputs."""
        return ["actions"]


class _TorchMultiEncoderSimBaModel(nn.Module):
    """Export a SimBa policy with two or three image encoders."""

    def __init__(self, model: SimBaModel) -> None:
        super().__init__()
        if len(model.encoded_obs_groups) not in (2, 3):
            raise ValueError("Multi-encoder export requires two or three encoded groups.")
        groups = model.encoded_obs_groups
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.encoder_normalizer_1 = copy.deepcopy(model.encoder_normalizers[groups[0]])
        self.encoder_normalizer_2 = copy.deepcopy(model.encoder_normalizers[groups[1]])
        self.encoder_1 = copy.deepcopy(model.encoders[groups[0]])
        self.encoder_2 = copy.deepcopy(model.encoders[groups[1]])
        self.has_third_encoder = len(groups) == 3
        self.encoder_normalizer_3 = (
            copy.deepcopy(model.encoder_normalizers[groups[2]]) if self.has_third_encoder else nn.Identity()
        )
        self.encoder_3 = copy.deepcopy(model.encoders[groups[2]]) if self.has_third_encoder else nn.Identity()
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module() if model.distribution is not None else nn.Identity()
        )

    def forward(
        self, state: torch.Tensor, image_1: torch.Tensor, image_2: torch.Tensor, image_3: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Run deterministic inference from state and two or three image tensors."""
        parts = [
            self.obs_normalizer(state),
            self.encoder_1(self.encoder_normalizer_1(image_1)),
            self.encoder_2(self.encoder_normalizer_2(image_2)),
        ]
        if self.has_third_encoder:
            assert image_3 is not None
            parts.append(self.encoder_3(self.encoder_normalizer_3(image_3)))
        return self.deterministic_output(self.mlp(torch.cat(parts, dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        """Reset recurrent state (no-op for this feed-forward model)."""
        pass


class _OnnxMultiEncoderSimBaModel(_TorchMultiEncoderSimBaModel):
    def __init__(self, model: SimBaModel, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose
        self.state_dim = model.obs_dim
        self.encoded_input_shapes = [model.encoder_input_shapes[group] for group in model.encoded_obs_groups]
        self.encoded_obs_groups = model.encoded_obs_groups

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        """Return representative state and image inputs."""
        return (torch.zeros(1, self.state_dim),) + tuple(torch.zeros(1, *shape) for shape in self.encoded_input_shapes)

    @property
    def input_names(self) -> list[str]:
        """Names of the ONNX inputs."""
        return ["obs", *self.encoded_obs_groups]

    @property
    def output_names(self) -> list[str]:
        """Names of the ONNX outputs."""
        return ["actions"]
