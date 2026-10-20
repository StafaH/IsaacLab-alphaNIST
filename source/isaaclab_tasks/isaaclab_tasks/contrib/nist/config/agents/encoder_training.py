# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Memory-bounded training execution for the Factory symmetry encoders."""

from collections.abc import Callable

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def encode_training_chunks(
    encoder: nn.Module,
    inputs: torch.Tensor,
    forward: Callable[[nn.Module, torch.Tensor], torch.Tensor],
    chunk_size: int,
    compile_training: bool,
) -> torch.Tensor:
    """Checkpoint encoder chunks, compiling their CUDA execution when requested.

    Compilation is lazy and caches a function rather than a module, preserving
    parameter names, optimizer references, and checkpoint keys. CPU execution
    uses eager checkpointing. Callers retain their eager inference/export path.

    Args:
        encoder: Module owning the parameters.
        inputs: Batched encoder observations.
        forward: Unbound eager encoder implementation.
        chunk_size: Maximum observations processed by each checkpointed call.
        compile_training: Whether to compile CUDA training chunks without
            introducing autocast or changing parameter precision.

    Returns:
        Concatenated encoder features in the original batch order.
    """
    if inputs.shape[0] == 0:
        return forward(encoder, inputs)

    def block(module: nn.Module, part: torch.Tensor) -> torch.Tensor:
        return checkpoint(forward, module, part, use_reentrant=False, preserve_rng_state=False)

    if compile_training and inputs.is_cuda:
        compiled = getattr(encoder, "_compiled_training_chunk", None)
        if compiled is None:
            compiled = torch.compile(block, fullgraph=True, mode="default", dynamic=False)
            encoder._compiled_training_chunk = compiled
        block = compiled
    return torch.cat([block(encoder, part) for part in inputs.split(chunk_size, dim=0)], dim=0)


def validate_encoder_training(chunk_size: int | None, compile_training: bool) -> None:
    """Validate encoder execution settings before constructing a training runner.

    Args:
        chunk_size: Maximum observations per chunk, or None for eager execution.
        compile_training: Whether CUDA training compilation is requested.

    Raises:
        ValueError: If chunking is invalid or compilation has no chunk size.
    """
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
        raise ValueError("training_chunk_size must be a positive integer or None.")
    if compile_training and chunk_size is None:
        raise ValueError("compile_training requires a positive training_chunk_size.")
