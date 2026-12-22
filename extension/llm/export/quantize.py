"""TorchAO source-transform quantization for ExecuTorch LLM export.

Applies quantization to nn.Linear and nn.Embedding layers in-place before
torch.export(). This is the source-transform counterpart to quantizer_lib.py
(which handles PT2E graph-mode quantization).

Supported linear configs: "4w", "8w", "8da4w", "8da8w", "fpa4w", "nvfp4".
Supported embedding configs: "4w", "8w", "nvfp4".

Usage:
    from executorch.extension.llm.export.quantize import quantize_model_
    quantize_model_(model, qlinear_config="8da4w", qembedding_config="4w")
"""

from typing import Optional

import torch
from executorch.exir._warnings import experimental
from executorch.extension.export_util.quantization import (
    check_shape_compatible,
    default_group_size as _default_group_size,
    make_embedding_config as _make_embedding_config,
    make_linear_config,
)


def _module_filter(
    module_type, config_name: str, group_size: int, skip_incompatible_shapes: bool
):
    def matches(module, fqn):
        return isinstance(module, module_type) and check_shape_compatible(
            module, fqn, config_name, group_size, skip_incompatible_shapes
        )

    return matches


@experimental("quantize_model_ is experimental and may change without notice.")
def quantize_model_(
    module: torch.nn.Module,
    qlinear_config: Optional[str] = None,
    qlinear_group_size: Optional[int] = None,
    qlinear_packing_format: Optional[str] = None,
    qembedding_config: Optional[str] = None,
    qembedding_group_size: Optional[int] = None,
    tie_word_embeddings: bool = False,
    skip_incompatible_shapes: bool = False,
) -> None:
    """Quantize linear and embedding layers in a module in-place.

    .. warning::

        This API is experimental and may change without notice.

    Args:
        module: The PyTorch module to quantize.
        qlinear_config: Quantization config for linear layers
            ("4w", "8w", "8da4w", "8da8w", "fpa4w", "nvfp4").
        qlinear_group_size: Group size for linear quantization.
            Defaults to 16 for nvfp4, 32 for 4w/8da4w, 0 (per-axis) for 8w/8da8w.
        qlinear_packing_format: Packing format for linear layers
            (e.g., "tile_packed_to_4d").
        qembedding_config: Quantization config for embedding layers
            ("4w", "8w", "nvfp4").
        qembedding_group_size: Group size for embedding quantization.
            Defaults to 16 for nvfp4, 32 for 4w, 0 (per-axis) for 8w.
        tie_word_embeddings: If True and both linear and embedding use the
            same quantization, re-tie lm_head.weight to embed_tokens.weight
            after quantization.
        skip_incompatible_shapes: If True, silently skip layers with
            incompatible weight shapes. If False (default), raise RuntimeError.
    """
    if not qlinear_config and not qembedding_config:
        return

    from torchao.quantization.quant_api import quantize_

    # Metal only supports linear weight conversion.
    if qembedding_config and qlinear_config != "fpa4w":
        if qembedding_group_size is None:
            qembedding_group_size = _default_group_size(qembedding_config)
        config = _make_embedding_config(qembedding_config, qembedding_group_size)
        print(
            f"  Applying {qembedding_config} embedding quantization "
            f"(group_size={qembedding_group_size})..."
        )
        quantize_(
            module,
            config,
            filter_fn=_module_filter(
                torch.nn.Embedding,
                qembedding_config,
                qembedding_group_size,
                skip_incompatible_shapes,
            ),
        )

    if qlinear_config:
        if qlinear_group_size is None:
            qlinear_group_size = _default_group_size(qlinear_config)
        config = make_linear_config(
            qlinear_config, qlinear_group_size, qlinear_packing_format
        )
        print(
            f"  Applying {qlinear_config} linear quantization "
            f"(group_size={qlinear_group_size}, packing={qlinear_packing_format})..."
        )
        quantize_(
            module,
            config,
            filter_fn=_module_filter(
                torch.nn.Linear,
                qlinear_config,
                qlinear_group_size,
                skip_incompatible_shapes,
            ),
        )

    # Re-tie word embeddings after quantization if both use the same config
    if (
        tie_word_embeddings
        and qlinear_config == qembedding_config
        and hasattr(module, "lm_head")
        and hasattr(module, "model")
    ):
        embed = getattr(module.model, "embed_tokens", None)
        if embed is not None:
            module.lm_head.weight = embed.weight
            print("  Re-tied lm_head weights to embedding (tie_word_embeddings=True)")
