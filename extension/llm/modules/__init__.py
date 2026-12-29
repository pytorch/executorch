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
    # Keep __getattr__ hidden from type checkers so they reject misspelled imports.
    # Importing .rope or .turboquant should load neither torchtune nor the
    # distributed tensor dependencies of _position_embeddings.
    _LAZY_IMPORTS = {
        "TilePositionalEmbedding": "_position_embeddings",
        "TiledTokenPositionalEmbedding": "_position_embeddings",
        "replace_tile_positional_embedding": "_position_embeddings",
        "replace_tiled_token_positional_embedding": "_position_embeddings",
        "MultiHeadAttention": "attention",
        "replace_mha_with_inference_mha": "attention",
        "KVCache": "kv_cache",
    }
    _LAZY_SUBMODULES = set(_LAZY_IMPORTS.values())

    def __getattr__(name: str) -> object:
        owner = _LAZY_IMPORTS.get(name, name)
        if owner not in _LAZY_SUBMODULES:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        try:
            module = importlib.import_module(f".{owner}", __name__)
            return module if name == owner else getattr(module, name)
        except AttributeError as exc:
            raise ImportError(
                f"Failed to load {__name__}.{owner} while resolving {name!r}"
            ) from exc

    def __dir__() -> list[str]:
        return sorted(set(globals()).union(__all__, _LAZY_SUBMODULES))
