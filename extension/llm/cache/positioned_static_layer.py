# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import inspect

import torch
from transformers.cache_utils import StaticLayer


class PositionedStaticLayer(StaticLayer):
    """Set ``positions`` to the graph's cache position input before each update."""

    positions: torch.Tensor

    @classmethod
    def replacing(
        cls, old: StaticLayer, dtype: torch.dtype, max_cache_len: int | None = None
    ) -> "PositionedStaticLayer":
        layer = cls(max_cache_len or old.max_cache_len)
        keys = old.keys[:, :, :1].to(dtype)
        values = old.values[:, :, :1].to(dtype)
        # transformers 4 sizes both buffers from the keys alone.
        if len(inspect.signature(layer.lazy_initialization).parameters) == 1:
            layer.lazy_initialization(keys)
        else:
            layer.lazy_initialization(keys, values)
        layer.dtype = dtype
        return layer

    def update(self, key_states, value_states, *args, **kwargs):
        self.keys.index_copy_(2, self.positions, key_states.to(self.dtype))
        self.values.index_copy_(2, self.positions, value_states.to(self.dtype))
        return self.keys, self.values
