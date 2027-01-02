#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Tests for the GGUF Q4_K / Q5_K / Q6_K embedding lowering.

An ``nn.Embedding`` whose weight is an ``ExportableGGUFTensor`` exports to
``embedding(torchao::dequantize_gguf(weight, ggml_type, ...), indices)``. The MLX
``GGUF_QUANTIZED_EMBEDDING`` pattern matches that subgraph and lowers it to fused
gather Metal kernels. These tests compare the kernel against the eager reference
(``gguf``-package dequant + ``F.embedding``) on the same packed table.

Usage::

    python -m executorch.backends.mlx.custom_kernel_ops.gguf.test.test_embedding run
    python -m executorch.backends.mlx.custom_kernel_ops.gguf.test.test_embedding list
"""

from typing import List, Tuple

# Importing the patterns module registers GGUF_QUANTIZED_LINEAR / _EMBEDDING.
import executorch.backends.mlx.custom_kernel_ops.gguf.patterns  # noqa: F401
import torch
import torch.nn as nn
from executorch.backends.mlx.custom_kernel_ops.gguf.test.test_linear import (
    _BLOB_MAKERS,
    _emit_direct_gguf_env,
    _mlx_native_dequant,
    _q4k_mlx_native_dequant,
)
from executorch.backends.mlx.test.test_utils import OpTestCase
from executorch.extension.llm.export.gguf import ExportableGGUFTensor


def _make_gguf_embedding_model(
    vocab: int,
    K: int,
    ggml_type: str = "q6_k",
    seed: int = 0,
    uniform: bool = False,
) -> nn.Module:
    emb = nn.Embedding(vocab, K)
    blob = _BLOB_MAKERS[ggml_type](vocab, K, seed=seed, uniform=uniform)
    emb.weight = nn.Parameter(
        ExportableGGUFTensor.from_raw(blob, ggml_type, torch.bfloat16),
        requires_grad=False,
    )
    return emb


class GGUFEmbeddingTest(OpTestCase):
    name = "gguf_embedding"
    # Reference dequant runs in fp32 (gguf) then casts to bf16; the kernel
    # dequantizes per element to bf16, so allow bf16 tolerance.
    rtol = 2e-2
    atol = 2e-2

    def __init__(
        self,
        vocab: int = 512,
        K: int = 256,
        idx_shape: Tuple[int, ...] = (8,),
        ggml_type: str = "q6_k",
        emit_direct_gguf: bool = True,
        uniform: bool = False,
        bad_ids: bool = False,
    ):
        self.vocab = vocab
        self.K = K
        self.idx_shape = idx_shape
        self.ggml_type = ggml_type
        self.emit_direct_gguf = emit_direct_gguf
        self.uniform = uniform
        self.bad_ids = bad_ids
        shp = "x".join(str(d) for d in idx_shape)
        tag = f"gguf_embedding_{ggml_type}_v{vocab}_k{K}_idx{shp}"
        if not emit_direct_gguf:
            tag += "_mlx_native"
        if uniform:
            tag += "_merged"
        if bad_ids:
            tag += "_bad_ids"
        self.name = tag

    @classmethod
    def get_test_configs(cls) -> List["GGUFEmbeddingTest"]:
        return [
            cls(vocab=512, K=256, idx_shape=(1,)),
            cls(vocab=512, K=256, idx_shape=(8,)),
            cls(vocab=512, K=256, idx_shape=(64,)),
            cls(vocab=512, K=512, idx_shape=(8,)),
            cls(vocab=512, K=1024, idx_shape=(4,)),
            cls(vocab=300, K=256, idx_shape=(16,)),  # vocab not tile-aligned
            cls(vocab=512, K=256, idx_shape=(2, 3)),  # multi-dim indices
            # Real Gemma-4-31B embed width (K=5376, 21 Q6_K blocks/row). Vocab is
            # kept small so the packed weight fits CI-runner GPU buffer limits; the
            # gather + per-row dequant path is identical regardless of vocab.
            cls(vocab=2048, K=5376, idx_shape=(8,)),
            cls(vocab=512, K=256, idx_shape=(8,), ggml_type="q4_k"),
            cls(vocab=512, K=512, idx_shape=(8,), ggml_type="q4_k"),
            cls(vocab=512, K=256, idx_shape=(2, 3), ggml_type="q4_k"),
            cls(vocab=2048, K=5376, idx_shape=(8,), ggml_type="q4_k"),
            cls(
                vocab=512,
                K=256,
                idx_shape=(8,),
                ggml_type="q4_k",
                emit_direct_gguf=False,
            ),
            # Q5_K: fused gather. Single / batched / multi-dim indices, a
            # non-tile-aligned vocab, and a production embed width.
            cls(vocab=512, K=256, idx_shape=(1,), ggml_type="q5_k"),
            cls(vocab=512, K=256, idx_shape=(8,), ggml_type="q5_k"),
            cls(vocab=512, K=1024, idx_shape=(4,), ggml_type="q5_k"),
            cls(vocab=300, K=256, idx_shape=(16,), ggml_type="q5_k"),
            cls(vocab=512, K=256, idx_shape=(2, 3), ggml_type="q5_k"),
            cls(vocab=2048, K=5376, idx_shape=(8,), ggml_type="q5_k"),
            # Q5_K MLX-native gather (bits=5 affine dequantize).
            cls(
                vocab=512,
                K=256,
                idx_shape=(8,),
                ggml_type="q5_k",
                emit_direct_gguf=False,
            ),
            cls(
                vocab=512,
                K=256,
                idx_shape=(2, 3),
                ggml_type="q5_k",
                emit_direct_gguf=False,
            ),
            # Group-size upgrade: uniform sub-blocks merge to a larger group
            # size, so the gather runs at gs>32 (and q6_k's native path fires).
            cls(
                vocab=512,
                K=512,
                idx_shape=(8,),
                ggml_type="q4_k",
                emit_direct_gguf=False,
                uniform=True,
            ),
            cls(
                vocab=512,
                K=512,
                idx_shape=(8,),
                ggml_type="q5_k",
                emit_direct_gguf=False,
                uniform=True,
            ),
            cls(
                vocab=512,
                K=512,
                idx_shape=(8,),
                ggml_type="q6_k",
                emit_direct_gguf=False,
                uniform=True,
            ),
            cls(
                vocab=512,
                K=512,
                idx_shape=(2, 3),
                ggml_type="q6_k",
                emit_direct_gguf=False,
                uniform=True,
            ),
            # Out-of-range and negative token ids through each fused kernel,
            # and through the MLX-native gather.
            cls(vocab=300, K=256, idx_shape=(10,), ggml_type="q4_k", bad_ids=True),
            cls(vocab=300, K=256, idx_shape=(10,), ggml_type="q5_k", bad_ids=True),
            cls(vocab=300, K=256, idx_shape=(10,), ggml_type="q6_k", bad_ids=True),
            cls(
                vocab=300,
                K=256,
                idx_shape=(10,),
                ggml_type="q4_k",
                emit_direct_gguf=False,
                bad_ids=True,
            ),
            cls(
                vocab=300,
                K=256,
                idx_shape=(10,),
                ggml_type="q5_k",
                emit_direct_gguf=False,
                bad_ids=True,
            ),
        ]

    def generate_test_files(self, verbose: bool = False):
        with _emit_direct_gguf_env(self.emit_direct_gguf):
            return super().generate_test_files(verbose=verbose)

    def get_edge_compile_config(self):
        from executorch.exir import EdgeCompileConfig

        # The dequantize_gguf custom op isn't a core ATen op; skip IR validity.
        return EdgeCompileConfig(_check_ir_validity=False)

    def create_model(self) -> nn.Module:
        return _make_gguf_embedding_model(
            self.vocab, self.K, self.ggml_type, uniform=self.uniform
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.bad_ids:
            v = self.vocab
            # 2**32 gives a wrong row if a kernel cuts the id to 32 bits
            # before it checks or clamps it.
            ids = [v, 10 * v, -1, -v, -10 * v, 3, v - 1, 0, 2**32, -(2**32) - 1]
            return (torch.tensor(ids).reshape(self.idx_shape),)
        torch.manual_seed(0)
        indices = torch.randint(0, self.vocab, self.idx_shape, dtype=torch.int64)
        return (indices,)

    def _native_fires(self) -> bool:
        # MLX-native gather runs when direct emission is off and the weight
        # merges to an MLX group size: q4_k/q5_k always (native 32); q6_k
        # (native 16) only when merging reaches >= 32 (uniform fixtures).
        if self.emit_direct_gguf:
            return False
        if self.ggml_type in ("q4_k", "q5_k"):
            return True
        return self.uniform

    def compute_expected_outputs(self, model, test_inputs):
        ids, v = test_inputs[0], self.vocab
        if self._native_fires():
            if self.bad_ids:
                # Eager raises on a bad id; the MLX-native gather clamps it like
                # gather, and % v turns a clamped negative id into its position
                # from the end.
                ids = ids.clamp(-v, v - 1) % v
            if model.weight.ggml_type == "q4_k":
                weight = _q4k_mlx_native_dequant(model.weight, model.weight.orig_dtype)
            else:
                weight = _mlx_native_dequant(model.weight, model.weight.orig_dtype)
            out = torch.nn.functional.embedding(ids, weight)
            return [out.to(model.weight.orig_dtype)]
        if self.bad_ids:
            # The fused kernels return a row of zeros for a bad id.
            bad = (ids < 0) | (ids >= v)
            return model(ids.clamp(0, v - 1)).masked_fill(bad.unsqueeze(-1), 0)
        return model(*test_inputs)


def _main() -> None:  # noqa: C901
    import argparse
    import sys

    from executorch.backends.mlx.test.test_utils import rebuild_op_test_runner

    parser = argparse.ArgumentParser(
        description="Test GGUF Q4_K / Q5_K / Q6_K embedding lowering"
    )
    parser.add_argument("action", choices=["generate", "compare", "run", "list"])
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    if args.rebuild and not rebuild_op_test_runner(verbose=args.verbose):
        sys.exit(1)

    configs = GGUFEmbeddingTest.get_test_configs()

    if args.action == "list":
        for cfg in configs:
            print(f"  {cfg.name}")
        sys.exit(0)

    if args.config:
        configs = [c for c in configs if c.name == args.config]
        if not configs:
            print(f"No config matching '{args.config}'")
            sys.exit(1)

    passed = 0
    failed = 0
    failed_names: List[str] = []

    for test in configs:
        if args.action == "generate":
            pte_path, _, _ = test.generate_test_files(verbose=args.verbose)
            print(f"Generated: {pte_path}")
        elif args.action == "compare":
            actual_path = test.get_test_dir() / "actual_output.bin"
            ok, msg = test.compare_with_actual(actual_path)
            print(f"{'✓' if ok else '✗'} {test.name}: {msg}")
            passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)
            if not ok:
                failed_names.append(test.name)
        elif args.action == "run":
            ok = test.run_test(verbose=args.verbose)
            passed, failed = (passed + 1, failed) if ok else (passed, failed + 1)
            if not ok:
                failed_names.append(test.name)

    if args.action in ("run", "compare"):
        print(f"\nPassed: {passed}, Failed: {failed}")
        if failed_names:
            print(f"Failed: {', '.join(failed_names)}")
        sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    _main()
