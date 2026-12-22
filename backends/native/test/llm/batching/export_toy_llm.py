# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a tiny random Llama with an off-graph KV cache and selected logits,
for test_native_executor.cpp:

    python backends/native/test/llm/batching/export_toy_llm.py toy.ptn
    ET_NATIVE_BATCHING_PTN=toy.ptn native_batching_test

With --multimodal it also exports token_embedding and text_decoder, the
methods a prompt with media rows runs. --max_seq_length sets the most tokens
one call takes (default 16); --token_embedding_min_rows the fewest rows
token_embedding takes (default 1), for a package the executor refuses.
"""

import argparse
import contextlib
import sys
import tempfile
from collections.abc import Iterator
from unittest import mock

from executorch.backends.native.examples.hf_llm import export_hf_llm
from torch.export import Dim
from transformers import LlamaConfig


@contextlib.contextmanager
def _token_embedding_min_rows(rows: int) -> Iterator[None]:
    """Exports token_embedding, the one method whose only input is input_ids,
    taking at least `rows` rows."""
    export = export_hf_llm.export

    def narrowed(module, args, dynamic_shapes=None, **kwargs):
        if dynamic_shapes is not None and set(dynamic_shapes) == {"input_ids"}:
            seq = dynamic_shapes["input_ids"][1]
            dynamic_shapes = {
                "input_ids": {1: Dim("embedding_rows", min=rows, max=seq.max)}
            }
        return export(module, args, dynamic_shapes=dynamic_shapes, **kwargs)

    with mock.patch.object(export_hf_llm, "export", narrowed):
        yield


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--multimodal", action="store_true")
    parser.add_argument("--max_seq_length", type=int, default=16)
    parser.add_argument("--token_embedding_min_rows", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as model:
        LlamaConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=256,
        ).save_pretrained(model)
        argv = [
            "export_hf_llm",
            "--model",
            model,
            "--random_weights",
            "--offgraph_cache",
            "--logits_to_keep",
            "selected",
            "--max_seq_length",
            str(args.max_seq_length),
            "--output",
            args.output,
        ]
        if args.multimodal:
            argv += ["--embeddings_methods", "on"]
        with mock.patch.object(sys, "argv", argv), _token_embedding_min_rows(
            args.token_embedding_min_rows
        ):
            export_hf_llm.main()


if __name__ == "__main__":
    main()
