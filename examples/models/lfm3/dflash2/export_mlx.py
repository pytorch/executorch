# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export LFM3 + its DFlash2 drafter to one MLX program with two methods.

- ``target(tokens [1, S], input_pos [1]) -> (argmax [1, S], taps [1, S, T])``
  for prefill chunks, plain decoding and block verification. KV and
  convolution state roll back by position, so rejected tokens need no extra
  call.
- ``draft(anchor [1], new_taps [1, n, T], input_pos [1]) -> tokens [block - 1]``.

    python -m executorch.examples.models.lfm3.dflash2.export_mlx \\
        --output lfm3_dflash2_mlx.pte
"""

import argparse
import json
from pathlib import Path

import torch
from executorch.examples.models.lfm3.convert_weights import (
    lfm_3_to_meta,
    load_checkpoint,
)
from executorch.examples.models.lfm3.dflash2.build_draft_vocab import load_draft_vocab
from executorch.examples.models.lfm3.dflash2.convert_draft import (
    load_lfm3_dflash2_draft,
)
from executorch.examples.models.lfm3.dflash2.proposer import (
    DraftLattice,
    DraftProposer,
    reduced_lm_head,
)
from executorch.examples.models.lfm3.dflash2.target import (
    TargetWithTaps,
    use_rewindable_short_convs,
)
from executorch.examples.models.llama.llama_transformer import construct_transformer
from executorch.examples.models.llama.model_args import ModelArgs
from torch import nn
from torch.export import Dim

_CONFIG = Path(__file__).parent.parent / "config" / "1_7b_config.json"


def build_target(
    weights: dict[str, torch.Tensor],
    tap_layers: list[int],
    max_seq_len: int,
    max_context_len: int,
    dtype: torch.dtype,
) -> TargetWithTaps:
    """LFM3 with KV caches, MLX attention and rewindable convolutions."""
    from executorch.backends.mlx.llm.source_transformation import (
        replace_et_kv_cache_with_mlx,
        transform_attention_mha_to_mlx,
    )
    from executorch.examples.models.llama.source_transformation.rms_norm import (
        replace_rms_norm_with_native_rms_norm,
    )

    config = json.loads(_CONFIG.read_text())
    config.update(
        use_kv_cache=True,
        enable_dynamic_shape=True,
        generate_full_logits=True,
        max_seq_len=max_seq_len,
        max_context_len=max_context_len,
    )
    model = construct_transformer(ModelArgs(**config)).eval().to(dtype)
    missing, unexpected = model.load_state_dict(weights, strict=False, assign=True)
    if unexpected or any(name in dict(model.named_parameters()) for name in missing):
        raise ValueError(f"LFM3 weights: missing {missing}, unexpected {unexpected}")
    model = model.to(dtype)
    transform_attention_mha_to_mlx(model)
    replace_et_kv_cache_with_mlx(model)
    replace_rms_norm_with_native_rms_norm(model)
    use_rewindable_short_convs(model, max_seq_len)
    return TargetWithTaps(model.to(dtype), tap_layers, greedy=True).eval()


def main() -> None:
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--draft", default="LiquidAI/LFM3-1.7B-DFlash2")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--block-size",
        type=int,
        default=8,
        help="Tokens per verification, anchor included (the drafter supports up to 16)",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=128,
        help="Most tokens per target call (prefill chunk); at least the block size",
    )
    parser.add_argument("--max-context-len", type=int, default=2048)
    parser.add_argument(
        "--qlinear",
        choices=["4w", "8w", "none"],
        default="4w",
        help="Weight quantization",
    )
    parser.add_argument("--qgroup-size", type=int, default=64)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument(
        "--draft-vocab",
        help="JSON list of token ids the drafter may propose (build_draft_vocab.py)",
    )
    parser.add_argument(
        "--tree-nodes",
        type=int,
        default=0,
        help="Verify a draft tree of this many nodes instead of a chain (tree.py)",
    )
    args = parser.parse_args()

    import executorch.exir as exir
    from executorch.backends.mlx.partitioner import MLXPartitioner
    from executorch.backends.mlx.passes import get_default_passes
    from executorch.exir import EdgeCompileConfig
    from executorch.exir.capture._config import ExecutorchBackendConfig
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.extension.llm.export.quantize import quantize_model_

    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    patterns = ["*.json", "*.safetensors"]
    target_dir = Path(snapshot_download(args.target, allow_patterns=patterns))
    draft_dir = Path(snapshot_download(args.draft, allow_patterns=patterns))

    draft = load_lfm3_dflash2_draft(
        draft_dir, args.block_size, args.max_context_len, dtype=dtype
    )
    block_size = draft.config.block_size
    if args.max_seq_len < block_size:
        raise ValueError(f"--max-seq-len must be at least the block size {block_size}")

    hf_config = json.loads((target_dir / "config.json").read_text())
    weights = lfm_3_to_meta(load_checkpoint(str(target_dir)), hf_config)
    target = build_target(
        weights,
        draft.config.target_layers,
        args.max_seq_len,
        args.max_context_len,
        dtype,
    )
    del weights
    lm_head = target.model.output
    draft_vocab = None
    if args.draft_vocab:
        # LFM3 ties its LM head to the embeddings; take the rows before quantizing.
        draft_vocab = load_draft_vocab(args.draft_vocab)
        lm_head = reduced_lm_head(target.model.tok_embeddings.weight, draft_vocab)
    if args.qlinear != "none":
        quantize_model_(
            target,
            qlinear_config=args.qlinear,
            qlinear_group_size=args.qgroup_size,
            qembedding_config=args.qlinear,
            qembedding_group_size=args.qgroup_size,
        )
        for module in (draft, lm_head) if draft_vocab is not None else (draft,):
            quantize_model_(
                nn.Sequential(module),
                qlinear_config=args.qlinear,
                qlinear_group_size=args.qgroup_size,
            )
    proposer = (DraftLattice if args.tree_nodes else DraftProposer)(
        draft,
        target.model.tok_embeddings,
        lm_head,
        args.max_context_len,
        draft_vocab,
    ).eval()
    constants = {}
    if args.tree_nodes:
        from executorch.examples.models.lfm3.dflash2.tree import TreeTarget

        if args.tree_nodes + 1 > args.max_seq_len:
            raise ValueError("--tree-nodes must leave room for the anchor")
        conv_width = next(m.L_cache for m in target.modules() if hasattr(m, "L_cache"))
        target = TreeTarget(target).eval()
        constants = {"get_tree_nodes": args.tree_nodes, "get_conv_width": conv_width}

    taps_dim = len(draft.config.target_layers) * draft.config.dim
    seq = Dim("seq", min=1, max=args.max_seq_len)
    ctx = Dim("new_ctx", min=1, max=args.max_context_len)
    with torch.no_grad():
        if args.tree_nodes:
            from executorch.examples.models.lfm3.dflash2.tree import chain_inputs

            n = args.tree_nodes + 1
            target_ep = torch.export.export(
                target,
                (torch.zeros(1, n, dtype=torch.long), torch.tensor([0]))
                + chain_inputs(n, block_size, constants["get_conv_width"]),
                dynamic_shapes=(
                    {1: seq},
                    None,
                    {0: seq},
                    {0: seq, 1: seq},
                    {0: seq},
                    None,
                    None,
                ),
                strict=False,
            )
        else:
            target_ep = torch.export.export(
                target,
                (torch.zeros(1, block_size, dtype=torch.long), torch.tensor([0])),
                dynamic_shapes=({1: seq}, None),
                strict=False,
            )
        draft_ep = torch.export.export(
            proposer,
            (
                torch.tensor([1]),
                torch.zeros(1, 8, taps_dim, dtype=dtype),
                torch.tensor([0]),
            ),
            dynamic_shapes=(None, {1: ctx}, None),
            strict=False,
        )

    edge = exir.to_edge_transform_and_lower(
        {"target": target_ep, "draft": draft_ep},
        transform_passes=get_default_passes(),
        partitioner=[MLXPartitioner()],
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=True
        ),
        constant_methods={
            "get_max_seq_len": args.max_seq_len,
            "get_max_context_len": args.max_context_len,
            "get_block_size": block_size,
            "get_bos_id": 124894,
            "get_eos_ids": [124900],
            **constants,
        },
    )
    for method in ("target", "draft"):
        graph = edge.exported_program(method).graph_module.graph
        left = sorted(
            {
                str(node.target)
                for node in graph.nodes
                if node.op == "call_function"
                and "executorch_call_delegate" not in str(node.target)
                and "getitem" not in str(node.target)
            }
        )
        if left:
            raise RuntimeError(f"{method}: ops outside MLX: {left}")
    program = edge.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=True),
        )
    )
    Path(args.output).write_bytes(program.buffer)
    print(f"Saved {args.output} ({Path(args.output).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
