# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export Muse Glimmer for ExecuTorch's native backend.

Writes ``model.ptn`` to ``--output-dir``: the language model, run by the ggml
engine with the GGUF's quantized blocks and an off-graph KV cache, as
backends/native's ``export_hf_llm.py --offgraph_cache --logits_to_keep
selected`` exports it. Its methods:

- ``forward(tokens [1, T], positions [T], selector [K])``: logits [1, K, V].
- ``embed_text`` and ``forward_from_embeddings``, which decode prompts holding
  images.
- With ``--draft-gguf``: ``embed_raw`` and ``lm_head``, and ``forward`` and
  ``forward_from_embeddings`` also return the draft's target hidden states.
  The draft itself goes to ``draft.ptn``, with its own off-graph cache.

With ``--mmproj``, the vision encoder goes to ``vision.ptn``, its position
embeddings to ``pos_embed.bin``.

Example::

    python -m executorch.examples.models.muse_glimmer.export.export_native \\
      --hf assets/hf --gguf "$TARGET" --mmproj "$MMPROJ" --draft-gguf "$DRAFT" \\
      --output-dir exports/mg-native
"""

import argparse
import gc
import os

import torch

from executorch.backends.native.examples.hf_llm.export_hf_llm import (
    _load,
    load_gguf,
    OffGraphLastTokenLM,
)
from executorch.examples.models.muse_glimmer.export.common import (
    BoundMethodForward,
    export_vision_encoder,
)
from executorch.examples.models.muse_glimmer.source_transformations.native import (
    NativeDraft,
    NativeTarget,
)
from executorch.exir.native import to_native
from executorch.extension.llm.export.model_metadata import (
    write_cache_geometry,
    write_max_context_len,
)
from torch.export import Dim, export

# Metadata the runtime reads beside the cache geometry.
DFLASH_TARGET_LAYERS = "get_dflash_target_layers"
DFLASH_BLOCK_SIZE = "get_block_size"
DFLASH_MASK_TOKEN = "get_mask_token_id"
MAX_VISION_PATCHES = "get_max_vision_patches"


def _export(module, method, inputs, dynamic_shapes):
    with BoundMethodForward(module, method), torch.no_grad():
        return export(module, inputs, dynamic_shapes=dynamic_shapes, strict=True)


def export_target(args, draft_config):
    lm = _load(args.hf, args.layers, False, empty_weights=True, offgraph_cache=True)
    load_gguf(lm, args.gguf, truncated=bool(args.layers))
    layers = lm.config.text_config.num_hidden_layers
    taps = list(draft_config.target_layers) if draft_config else []
    if any(not 0 <= i < layers for i in taps):
        raise ValueError(f"draft taps {taps} exceed the target's {layers} layers")
    target = NativeTarget(lm, taps).eval()
    dim = lm.config.text_config.hidden_size
    steps = args.max_step_tokens
    seq = Dim("seq", min=1, max=steps)
    rows = Dim("rows", min=1, max=steps)
    tokens = torch.zeros((1, 6), dtype=torch.long)
    positions = torch.arange(6)
    # Two rows: export specializes a size of 1.
    selector = torch.tensor([0, 5])
    decode_shapes = ({1: seq}, {0: seq}, {0: rows})

    programs = {}
    programs["forward"] = _export(
        target, target.forward_tokens, (tokens, positions, selector), decode_shapes
    )
    programs["embed_text"] = _export(target, target.embed_text, (tokens,), ({1: seq},))
    programs["forward_from_embeddings"] = _export(
        target,
        target.forward_from_embeddings,
        (torch.zeros((1, 6, dim)), positions, selector),
        decode_shapes,
    )
    if draft_config is not None:
        programs["embed_raw"] = _export(
            target, target.embed_raw, (tokens,), ({1: seq},)
        )
        programs["lm_head"] = _export(
            target, target.lm_head, (torch.zeros((1, 2, dim)),), ({1: rows},)
        )
    metadata = OffGraphLastTokenLM(lm, 64, selected=True).metadata()
    if taps:
        metadata[DFLASH_TARGET_LAYERS] = taps
    print(f"lowering {sorted(programs)}")
    to_native(programs, metadata=metadata).save(
        os.path.join(args.output_dir, "model.ptn")
    )
    return metadata


def export_vision(args, model, table):
    table.numpy().tofile(os.path.join(args.output_dir, "pos_embed.bin"))
    programs = {
        "vision_encoder": export_vision_encoder(model, table, args.max_vision_patches)
    }
    to_native(programs, metadata={MAX_VISION_PATCHES: args.max_vision_patches}).save(
        os.path.join(args.output_dir, "vision.ptn")
    )


def export_draft(args, draft, config, max_context_len):
    for layer in draft.layers:
        # The native cache replaces the draft's own.
        del layer.self_attn.kv_cache
    module = NativeDraft(draft).eval()
    steps = args.max_step_tokens
    context, block = 4, 3
    with torch.no_grad():
        ep = export(
            module,
            (
                torch.zeros((1, block, config.dim)),
                torch.zeros((1, context, config.n_target_layers * config.dim)),
                torch.arange(context + block),
                torch.arange(context + block),
                torch.arange(context + block),
            ),
            dynamic_shapes=(
                {1: Dim("blocks", min=2, max=steps)},
                {1: Dim("context", min=1, max=steps)},
                {0: Dim.AUTO},
                {0: Dim.AUTO},
                {0: Dim.AUTO},
            ),
            strict=True,
        )
    n = config.n_layers
    pattern = config.sliding_window_pattern or [False] * n
    windows = [config.sliding_window if sliding else 0 for sliding in pattern]
    metadata = {
        name: value.tolist() if isinstance(value, torch.Tensor) else value
        for name, value in write_cache_geometry(
            [config.n_kv_heads] * n, [config.head_dim] * n, windows
        ).items()
    }
    metadata |= write_max_context_len(max_context_len)
    metadata[DFLASH_BLOCK_SIZE] = config.block_size
    metadata[DFLASH_MASK_TOKEN] = config.mask_token_id
    metadata[DFLASH_TARGET_LAYERS] = list(config.target_layers)
    to_native({"draft_forward": ep}, metadata=metadata).save(
        os.path.join(args.output_dir, "draft.ptn")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hf", required=True, help="Hugging Face config directory")
    parser.add_argument("--gguf", required=True, help="Target GGUF")
    parser.add_argument("--mmproj", help="Vision projector GGUF")
    parser.add_argument("--draft-gguf", help="DFlash draft GGUF")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-step-tokens", type=int, default=512)
    parser.add_argument("--max-vision-patches", type=int, default=4096)
    parser.add_argument(
        "--layers", type=int, default=0, help="Export only the first layers"
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mmproj:
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_mmproj_vision_model,
        )

        # backend="mlx" keeps the GGUF blocks, which the native package carries.
        model, table, _ = load_mmproj_vision_model(
            args.mmproj, backend="mlx", activation_dtype=torch.float32
        )
        export_vision(args, model, table.float())
        del model, table
        gc.collect()

    draft = config = None
    if args.draft_gguf:
        from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
            load_dflash_gguf,
        )

        # The draft's own cache buffers are dropped; keep them small.
        draft, config = load_dflash_gguf(
            args.draft_gguf,
            backend="mlx",
            max_seq_len=16,
            activation_dtype=torch.float32,
        )
        if config.selector_top_k:
            raise ValueError("native DFlash exports original DFlash drafts only")

    metadata = export_target(args, config)
    if draft is not None:
        export_draft(args, draft, config, metadata["get_max_context_len"])
    print(f"saved {args.output_dir}")


if __name__ == "__main__":
    main()
