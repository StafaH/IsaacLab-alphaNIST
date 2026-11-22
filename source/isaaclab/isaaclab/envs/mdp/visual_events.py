# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GPU visual appearance randomization terms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ...assets import VisualMaterialCfg
from ...managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from ...utils.backend_utils import FactoryBase

if TYPE_CHECKING:
    from .. import ManagerBasedEnv


class randomize_visual_material(ManagerTermBase):
    """Sample numeric material channels on device and issue one batched runtime renderer write.

    This term requires initialized materials and renderers; use ``startup`` for a fixed finish or
    ``reset`` to resample. ``operation`` selects absolute values, offsets, or multipliers relative to
    the initial material channels. Scalar samples preserve RGB ratios when scaling color.
    An independent device generator leaves global RNG state unchanged.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        if cfg.mode == "prestartup":
            raise ValueError("Visual-material writes do not support prestartup mode.")
        material_cfgs = cfg.params["materials"]
        material_cfgs = [material_cfgs] if isinstance(material_cfgs, SceneEntityCfg) else material_cfgs
        self._materials = [env.scene[material_cfg.name] for material_cfg in material_cfgs]
        if not self._materials:
            raise ValueError("Visual material randomization requires at least one material.")
        if not all(isinstance(material.cfg, VisualMaterialCfg) for material in self._materials):
            raise TypeError("Every material selector must resolve to a VisualMaterial asset.")
        scopes = {material.is_per_env for material in self._materials}
        if len(scopes) != 1:
            raise ValueError("Bucket and per-environment materials require separate event terms.")
        self._per_env = scopes.pop()
        generator = torch.Generator(device=env.device).manual_seed(torch.initial_seed())
        self._samplers = {
            channel: _compile_distribution(spec, env.device, generator)
            for channel, spec in cfg.params["channels"].items()
        }
        operation = cfg.params.get("operation", "abs")
        self._operations = {
            channel: operation[channel] if isinstance(operation, dict) else operation for channel in self._samplers
        }
        if any(value not in ("abs", "add", "scale") for value in self._operations.values()):
            raise ValueError("Material operations must be abs, add, or scale.")
        for channel in self._samplers:
            if not all(channel in material.channels for material in self._materials):
                raise ValueError(f"Channel {channel!r} must be declared by every selected material.")
        self._nominal = {
            channel: torch.stack([material.data[channel] for material in self._materials])
            for channel in self._samplers
            if self._operations[channel] != "abs"
        }
        if not self._per_env:
            self._nominal = {channel: values[:, 0] for channel, values in self._nominal.items()}

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        materials: list[SceneEntityCfg] | SceneEntityCfg,
        channels: dict[str, tuple | dict],
        operation: str | dict[str, str] = "abs",
    ) -> None:
        del materials, channels, operation
        if env_ids is None:
            env_ids = slice(None)
        count = len(range(env.scene.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        shape = (len(self._materials), count) if self._per_env else (len(self._materials),)
        sampled = {channel: sampler(shape) for channel, sampler in self._samplers.items()}
        for channel, nominal in self._nominal.items():
            reference = nominal[:, env_ids] if self._per_env else nominal
            values = sampled[channel]
            values = values.reshape(*values.shape, *((1,) * (reference.ndim - values.ndim)))
            sampled[channel] = reference + values if self._operations[channel] == "add" else reference * values
        env.sim.render_context.write_visual_materials(self._materials, sampled, env_ids if self._per_env else None)


class randomize_visual_shape(FactoryBase, ManagerTermBase):
    """Randomize visual channels per selected shape on backends that expose shape storage."""

    @classmethod
    def _get_backend(cls, cfg: EventTermCfg, env: ManagerBasedEnv) -> str:
        consumers = (
            *(cfg.backend.visualizer_type for cfg in env.sim.cfg.visualizer_cfgs if cfg.backend),
            *env.sim.render_context.renderer_types,
        )
        supported = ("newton_gl", "newton_rtx", "newton_warp", "newton_optix")
        if consumers and all(name in supported for name in consumers):
            return "newton"
        raise NotImplementedError(
            "This renderer has no per-shape visual storage; use one VisualMaterialCfg per randomized part."
        )


def _compile_distribution(spec: Any, device: str, generator: torch.Generator | None = None):
    """Compile one public distribution spec into a device sampler."""
    if isinstance(spec, dict) and "choices" in spec:
        values = torch.as_tensor(spec["choices"], dtype=torch.float32, device=device)

        def sample_choices(shape):
            return values[torch.randint(len(values), shape, device=device, generator=generator)]

        return sample_choices
    if isinstance(spec, dict):
        low = tuple(spec[key][0] for key in ("r", "g", "b"))
        high = tuple(spec[key][1] for key in ("r", "g", "b"))
    else:
        low, high = spec
    low = torch.as_tensor(low, dtype=torch.float32, device=device)
    high = torch.as_tensor(high, dtype=torch.float32, device=device)
    span = high - low
    trailing = () if low.ndim == 0 else tuple(low.shape)

    def sample_uniform(shape):
        return torch.rand((*shape, *trailing), device=device, generator=generator).mul_(span).add_(low)

    return sample_uniform
