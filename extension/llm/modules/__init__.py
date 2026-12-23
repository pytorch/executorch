# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
from typing import TYPE_CHECKING

__all__ = [
    "TilePositionalEmbedding",
    "TiledTokenPositionalEmbedding",
    "replace_tile_positional_embedding",
    "replace_tiled_token_positional_embedding",
    "MultiHeadAttention",
    "replace_mha_with_inference_mha",
    "KVCache",
]

if TYPE_CHECKING:
    from ._position_embeddings import (
        replace_tile_positional_embedding,
        replace_tiled_token_positional_embedding,
        TiledTokenPositionalEmbedding,
        TilePositionalEmbedding,
    )
    from .attention import MultiHeadAttention, replace_mha_with_inference_mha
    from .kv_cache import KVCache

else:
    # Importing .turboquant or .rope should not require torchtune.
    _LAZY_IMPORTS = {
        "TilePositionalEmbedding": "_position_embeddings",
        "TiledTokenPositionalEmbedding": "_position_embeddings",
        "replace_tile_positional_embedding": "_position_embeddings",
        "replace_tiled_token_positional_embedding": "_position_embeddings",
        "MultiHeadAttention": "attention",
        "replace_mha_with_inference_mha": "attention",
        "KVCache": "kv_cache",
    }
    _SUBMODULES = set(_LAZY_IMPORTS.values())

    def __getattr__(name: str) -> object:
        module_name = _LAZY_IMPORTS.get(name, name)
        if module_name not in _SUBMODULES:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        try:
            module = importlib.import_module(f".{module_name}", __name__)
            return module if name == module_name else getattr(module, name)
        except AttributeError as exc:
            raise ImportError(
                f"Failed to load {name!r} from {__name__}.{module_name}"
            ) from exc

    def __dir__() -> list[str]:
        return sorted(set(globals()).union(__all__, _SUBMODULES))
