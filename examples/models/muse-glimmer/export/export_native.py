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

With ``--mmproj``, the vision encoder goes to ``vision.ptn``, its position
embeddings to ``pos_embed.bin``.

Example::

    python -m executorch.examples.models.muse_glimmer.export.export_native \\
      --hf assets/hf --gguf "$TARGET" --mmproj "$MMPROJ" \\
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
    NativeTarget,
)
from executorch.exir.native import to_native
from torch.export import Dim, export

# Metadata the runtime reads from the vision package.
MAX_VISION_PATCHES = "get_max_vision_patches"


def _export(module, method, inputs, dynamic_shapes):
    with BoundMethodForward(module, method), torch.no_grad():
        return export(module, inputs, dynamic_shapes=dynamic_shapes, strict=True)


def export_target(args):
    lm = _load(args.hf, args.layers, False, empty_weights=True, offgraph_cache=True)
    load_gguf(lm, args.gguf, truncated=bool(args.layers))
    target = NativeTarget(lm).eval()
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
    metadata = OffGraphLastTokenLM(lm, 64, selected=True).metadata()
    print(f"lowering {sorted(programs)}")
    to_native(programs, metadata=metadata).save(
        os.path.join(args.output_dir, "model.ptn")
    )


def export_vision(args, model, table):
    table.numpy().tofile(os.path.join(args.output_dir, "pos_embed.bin"))
    programs = {
        "vision_encoder": export_vision_encoder(model, table, args.max_vision_patches)
    }
    to_native(programs, metadata={MAX_VISION_PATCHES: args.max_vision_patches}).save(
        os.path.join(args.output_dir, "vision.ptn")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hf", required=True, help="Hugging Face config directory")
    parser.add_argument("--gguf", required=True, help="Target GGUF")
    parser.add_argument("--mmproj", help="Vision projector GGUF")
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

    export_target(args)
    print(f"saved {args.output_dir}")


if __name__ == "__main__":
    main()
