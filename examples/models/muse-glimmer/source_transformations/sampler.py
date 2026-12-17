# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPU-side sampler: a Gumbel-max sample, or the argmax at temperature 0.

A single-output sampler that lets one exported program be re-driven with
different temperatures without re-export.
"""

from typing import Optional

import torch
from executorch.extension.llm.batching.sampler import argmax_last_dim


def sample(
    logits: torch.Tensor,
    temperature: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Draw one token per row: a Gumbel-max sample, or the argmax at temperature 0.

    Args:
        logits: ``[..., V]`` logits (already soft-capped).
        temperature: 0-D or shape ``[1]`` float tensor, one temperature for
            every row. Above 0, the token is a Gumbel-max sample of
            ``logits / temperature``, with temperatures below 1e-6 taken as
            1e-6; at 0 or below, the argmax of ``logits``. When ``None``,
            returns ``logits`` unchanged.

    Returns:
        ``[..., 1]`` float32 token IDs, or unmodified logits when
        ``temperature`` is ``None``.
    """
    if temperature is None:
        return logits
    return sample_token(logits, temperature).float()


def sample_token(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """``sample`` as ``[..., 1]`` int64 token IDs.

    Temperature 0 takes the argmax of ``logits`` itself rather than of logits
    divided by a tiny temperature, where the noise would still flip near-ties
    from run to run. The graph is the same at every temperature, so the noise
    is drawn either way. The clamp puts a floor of 1e-6 under positive
    temperatures.
    """
    scaled = logits / temperature.clamp(min=1e-6)
    noise = torch.rand_like(logits)
    gumbel = -torch.log(-torch.log(noise + 1e-20) + 1e-20)
    return argmax_last_dim(torch.where(temperature > 0, scaled + gumbel, logits))
