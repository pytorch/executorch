# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Submodules are loaded lazily so that importing a leaf module such as
# .rope does not pull in torchtune via .attention and .kv_cache.
import importlib
from typing import Any

_EXPORTS = {
    "TilePositionalEmbedding": "._position_embeddings",
    "TiledTokenPositionalEmbedding": "._position_embeddings",
    "replace_tile_positional_embedding": "._position_embeddings",
    "replace_tiled_token_positional_embedding": "._position_embeddings",
    "MultiHeadAttention": ".attention",
    "replace_mha_with_inference_mha": ".attention",
    "KVCache": ".kv_cache",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
