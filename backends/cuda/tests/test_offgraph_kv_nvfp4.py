# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 storage of the off-graph KV cache."""

import json
import unittest
from unittest import mock

import torch
from executorch.backends.cuda.passes.lower_offgraph_kv import (
    batched_sequence_max_segments,
    parse_offgraph_kv_manifest,
)
from executorch.backends.cuda.tests.nvfp4_test_utils import sweep
from executorch.backends.cuda.triton.kernels.nvfp4_kv import (
    nvfp4_kv_packed_dim,
    nvfp4_kv_store,
)

N_KV_HEADS = 2
N_Q_HEADS = 4
HEAD_DIMS = sweep((64, 128), (64,))
MAX_SEQS = 3


def _inputs(start: int, length: int, head_dim: int):
    q = torch.randn(1, N_Q_HEADS, length, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(
        1, N_KV_HEADS, length, head_dim, device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    return q, k, v, torch.arange(start, start + length, device="cuda")


def _packed(rows: int, head_dim: int):
    shape = (1, rows, N_KV_HEADS, nvfp4_kv_packed_dim(head_dim))
    return (
        torch.zeros(shape, device="cuda", dtype=torch.uint8),
        torch.zeros(shape, device="cuda", dtype=torch.uint8),
    )


def _bf16(rows: int, head_dim: int):
    shape = (1, rows, N_KV_HEADS, head_dim)
    return (
        torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
        torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
    )


def _unpack(storage: torch.Tensor, head_dim: int):
    """The in-graph cache's code [B, H_kv, S, D/2] and scale [B, H_kv, S, D/16]
    views of packed storage [B, S, H_kv, D/2 + D/16]."""
    codes = storage[..., : head_dim // 2]
    scales = storage[..., head_dim // 2 :]
    return codes.transpose(1, 2), scales.transpose(1, 2)


def _skip_if_no_cuda() -> None:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise unittest.SkipTest("NVIDIA CUDA required")


def _manifest(layout: str, **overrides) -> dict:
    manifest = {
        "version": 1,
        "layout": layout,
        "kv_dtype": "nvfp4",
        "maximum_capacity": 64,
        "max_write": 8,
        "layers": [
            {"layer_id": 0, "policy": "flat"},
            {"layer_id": 1, "policy": "ring", "window": 4},
        ],
    }
    if layout == "cell":
        manifest["max_cells"] = 64
    if layout == "batched-sequence":
        manifest["max_seqs"] = MAX_SEQS
        manifest["max_segments"] = batched_sequence_max_segments(MAX_SEQS)
    manifest.update(overrides)
    return manifest


class NVFP4ManifestTest(unittest.TestCase):
    def test_no_layout_stores_nvfp4_yet(self) -> None:
        for layout in ("sequence", "cell", "batched-sequence"):
            manifest = _manifest(layout, kv_dtype="bf16")
            manifest["layers"][0]["kv_dtype"] = "nvfp4"
            with self.subTest(layout), self.assertRaisesRegex(
                NotImplementedError, f"layer 0.*'{layout}' layout"
            ):
                parse_offgraph_kv_manifest(json.dumps(manifest).encode())


class NVFP4StoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def test_store_writes_the_in_graph_write_bytes(self) -> None:
        # Without K norm and RoPE the fused in-graph write quantizes the same
        # K/V; only the layout differs. Magnitudes span the E4M3 range and past
        # the 2688 clip, with exact zeros.
        torch.manual_seed(0)
        for head_dim in HEAD_DIMS:
            rows, tokens = 24, 10
            _, k, v, _ = _inputs(0, tokens, head_dim)
            k = k * torch.logspace(-6, 4, tokens, device="cuda")[None, None, :, None]
            k = k.to(torch.bfloat16)
            v[..., :16] = 0
            slots = torch.randperm(rows, device="cuda")[:tokens]
            slots[3] = -1
            slots[5] = rows
            # One row past the storage, which a slot of `rows` must not reach.
            k_buf, v_buf = _packed(rows + 1, head_dim)
            k_rows, v_rows = k_buf[:, :rows], v_buf[:, :rows]
            nvfp4_kv_store(k, v, slots, k_rows, v_rows)

            in_graph = [
                torch.zeros(1, N_KV_HEADS, rows, w, device="cuda", dtype=torch.uint8)
                for w in (head_dim // 2, head_dim // 16) * 2
            ]
            # The in-graph write refuses a position past its cache up front.
            torch.ops.triton.nvfp4_kv_write(
                k.transpose(1, 2),
                v.transpose(1, 2),
                torch.where(slots < rows, slots, -1),
                *in_graph,
            )
            packed = [t for rows_ in (k_rows, v_rows) for t in _unpack(rows_, head_dim)]
            for actual, expected in zip(packed, in_graph):
                self.assertTrue(torch.equal(actual, expected), head_dim)
            # Tokens at slots outside the storage are dropped, as the in-graph
            # write drops them.
            written = torch.zeros(rows, dtype=torch.bool, device="cuda")
            written[slots[(slots >= 0) & (slots < rows)]] = True
            self.assertFalse(k_rows[:, ~written].any())
            self.assertFalse(k_buf[:, rows].any() or v_buf[:, rows].any())

    def test_store_follows_the_training_scale_convention(self) -> None:
        # The activation quantizer's diagnostic block-scale convention reaches
        # the off-graph store: it still writes the in-graph write's bytes, and
        # an all-zero block gets the convention's 2**-9 floor (E4M3 byte 1).
        env = {"ET_CUDA_NVFP4_SCALE_CONVENTION": "training"}
        with mock.patch.dict("os.environ", env):
            self.test_store_writes_the_in_graph_write_bytes()
            _, k, v, _ = _inputs(0, 4, 64)
            k_rows, v_rows = _packed(4, 64)
            nvfp4_kv_store(
                k, torch.zeros_like(v), torch.arange(4, device="cuda"), k_rows, v_rows
            )
            self.assertTrue((_unpack(v_rows, 64)[1] == 1).all())

    def test_store_rejects_storage_of_another_width(self) -> None:
        _, k, v, _ = _inputs(0, 4, 64)
        k_rows, v_rows = _bf16(8, 64)
        packed, _ = _packed(8, 64)
        for k_storage, v_storage in ((k_rows, v_rows), (packed, v_rows)):
            with self.assertRaisesRegex(ValueError, "nvfp4_kv_store"):
                nvfp4_kv_store(
                    k, v, torch.arange(4, device="cuda"), k_storage, v_storage
                )


if __name__ == "__main__":
    unittest.main()
