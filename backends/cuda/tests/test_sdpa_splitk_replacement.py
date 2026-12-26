# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Test which SDPA calls ReplaceEdgeOpWithTritonOpPass replaces, and with which kernel.

Exports minimal models containing F.scaled_dot_product_attention through the
CUDA backend. CUDA routes eligible decode shapes to split-K, ROCm and other
shapes use standard SDPA, and calls neither kernel accepts stay with the
regular lowering.
"""

import importlib.util
import logging
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_cuda(tc: unittest.TestCase) -> None:
    if not torch.cuda.is_available():
        tc.skipTest("CUDA required")


def _require_splitk(tc: unittest.TestCase) -> None:
    if torch.version.hip is not None:
        tc.skipTest("split-K is off on ROCm")


def _require_regular_lowering_on_rocm(tc: unittest.TestCase) -> None:
    # On ROCm, AOTInductor's C++ wrapper fails to compile the regular lowering of
    # some SDPA calls: a generated kernel's argument types and names differ.
    # TODO: remove once https://github.com/pytorch/pytorch/issues/199619 is fixed.
    if torch.version.hip is not None:
        tc.skipTest("AOTInductor cannot lower this SDPA call on ROCm")


class SDPAModule(nn.Module):
    """Single-layer model with SDPA and a static KV cache buffer."""

    def __init__(self, n_heads, n_kv_heads, head_dim, kv_len):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        hidden = n_heads * head_dim
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.register_buffer(
            "k_cache", torch.zeros(1, n_kv_heads, kv_len, head_dim), persistent=False
        )
        self.register_buffer(
            "v_cache", torch.zeros(1, n_kv_heads, kv_len, head_dim), persistent=False
        )

    def forward(self, x: torch.Tensor, input_pos: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        self.k_cache.index_copy_(2, input_pos, k)
        self.v_cache.index_copy_(2, input_pos, v)
        y = F.scaled_dot_product_attention(
            q,
            self.k_cache,
            self.v_cache,
            enable_gqa=True,
        )
        return y.transpose(1, 2).contiguous().view(B, T, -1)


def _export_through_cuda_backend(model, example_args):
    """Export and lower through the CUDA backend (stops before to_executorch)."""
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from torch.export import export

    with torch.no_grad():
        ep = export(model, example_args, strict=True)

    return to_edge_transform_and_lower(
        {"decode": ep},
        partitioner={
            "decode": [
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("decode")]
                )
            ],
        },
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False,
            _skip_dim_order=True,
        ),
    )


def _capture_pass_logs(fn):
    """Run fn and return replacement pass log messages."""
    pass_logger = logging.getLogger("executorch.backends.cuda.triton.replacement_pass")
    prev_level = pass_logger.level
    pass_logger.setLevel(logging.INFO)
    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    pass_logger.addHandler(handler)
    try:
        return fn(), messages
    finally:
        pass_logger.removeHandler(handler)
        pass_logger.setLevel(prev_level)


class TestSplitKReplacement(unittest.TestCase):

    def setUp(self):
        _require_cuda(self)

    def test_below_threshold_uses_standard(self):
        """L_kv=128 < threshold (256) -> standard SDPA, no split-K."""
        model = SDPAModule(n_heads=4, n_kv_heads=2, head_dim=64, kv_len=128).to(
            torch.bfloat16
        )
        args = (
            torch.zeros(1, 1, 256, dtype=torch.bfloat16),
            torch.tensor([0], dtype=torch.long),
        )

        _, msgs = _capture_pass_logs(lambda: _export_through_cuda_backend(model, args))

        splitk = [m for m in msgs if "split-K" in m]
        self.assertEqual(len(splitk), 0, f"Expected no split-K. Got: {splitk}")

        replaced = [m for m in msgs if "Replaced" in m]
        self.assertTrue(
            any("1 nodes" in m for m in replaced),
            f"Expected 1 SDPA replaced with standard kernel. Log: {msgs}",
        )

    def test_at_threshold_uses_backend_kernel(self):
        """L_kv=256 selects split-K on CUDA and standard SDPA on ROCm."""
        model = SDPAModule(n_heads=4, n_kv_heads=2, head_dim=64, kv_len=256).to(
            torch.bfloat16
        )
        args = (
            torch.zeros(1, 1, 256, dtype=torch.bfloat16),
            torch.tensor([0], dtype=torch.long),
        )

        _, msgs = _capture_pass_logs(lambda: _export_through_cuda_backend(model, args))

        splitk = [m for m in msgs if "split-K" in m]
        expected = 0 if torch.version.hip is not None else 1
        self.assertEqual(
            len(splitk),
            expected,
            f"Expected {expected} split-K selections. Log: {msgs}",
        )
        if expected:
            self.assertIn("L_kv=256", splitk[0])

        replaced = [m for m in msgs if "Replaced" in m]
        self.assertTrue(
            any("1 nodes" in m for m in replaced),
            f"Expected 1 SDPA replaced with a Triton kernel. Log: {msgs}",
        )

    def test_large_kv_cache_uses_backend_kernel(self):
        """L_kv=4096 selects split-K on CUDA and standard SDPA on ROCm."""
        model = SDPAModule(n_heads=4, n_kv_heads=2, head_dim=64, kv_len=4096).to(
            torch.bfloat16
        )
        args = (
            torch.zeros(1, 1, 256, dtype=torch.bfloat16),
            torch.tensor([0], dtype=torch.long),
        )

        _, msgs = _capture_pass_logs(lambda: _export_through_cuda_backend(model, args))

        splitk = [m for m in msgs if "split-K" in m]
        expected = 0 if torch.version.hip is not None else 1
        self.assertEqual(
            len(splitk),
            expected,
            f"Expected {expected} split-K selections. Log: {msgs}",
        )
        if expected:
            self.assertIn("L_kv=4096", splitk[0])

        replaced = [m for m in msgs if "Replaced" in m]
        self.assertTrue(
            any("1 nodes" in m for m in replaced),
            f"Expected 1 SDPA replaced with a Triton kernel. Log: {msgs}",
        )

    def test_non_pow2_head_dim_uses_standard(self):
        """Non-power-of-2 head_dim -> standard SDPA even with large L_kv."""
        model = SDPAModule(n_heads=4, n_kv_heads=2, head_dim=96, kv_len=8192).to(
            torch.bfloat16
        )
        args = (
            torch.zeros(1, 1, 384, dtype=torch.bfloat16),
            torch.tensor([0], dtype=torch.long),
        )

        _, msgs = _capture_pass_logs(lambda: _export_through_cuda_backend(model, args))

        splitk = [m for m in msgs if "split-K" in m]
        self.assertEqual(len(splitk), 0, f"Expected no split-K for D=96. Got: {splitk}")


class MaskedSDPAModule(nn.Module):
    def __init__(self, is_causal=False, dropout_p=0.0):
        super().__init__()
        self.is_causal = is_causal
        self.dropout_p = dropout_p

    def forward(self, q, k, v, mask=None):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout_p,
            is_causal=self.is_causal,
        )


def _bf16(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16)


class TestUnsupportedSDPAStaysWithRegularLowering(unittest.TestCase):
    """SDPA calls the Triton kernels do not accept are left to the regular lowering."""

    def setUp(self):
        _require_cuda(self)

    def _logs(self, q, k, v, mask=None, **kwargs):
        model = MaskedSDPAModule(**kwargs)
        args = (q, k, v) if mask is None else (q, k, v, mask)
        _, msgs = _capture_pass_logs(lambda: _export_through_cuda_backend(model, args))
        return msgs

    def assertStays(self, msgs, reason):
        self.assertTrue(any(reason in m for m in msgs), msgs)
        self.assertTrue(any("Replaced 0 nodes" in m for m in msgs), msgs)

    def test_float_mask_is_not_replaced(self):
        _require_regular_lowering_on_rocm(self)
        q = _bf16(1, 2, 8, 16)
        mask = torch.zeros(1, 1, 8, 8, dtype=torch.bfloat16)
        self.assertStays(self._logs(q, q, q, mask), "attn_mask must have dtype")

    def test_float32_inputs_are_not_replaced(self):
        q = torch.randn(1, 2, 8, 16)
        self.assertStays(self._logs(q, q, q), "Expected bfloat16 inputs")

    def test_broadcast_bool_mask_is_not_replaced(self):
        q = _bf16(1, 2, 8, 16)
        mask = torch.ones(1, 1, 1, 8, dtype=torch.bool)
        self.assertStays(self._logs(q, q, q, mask), "attn_mask shape mismatch")

    def test_batch_1_mask_under_batch_2_is_not_replaced(self):
        q = _bf16(2, 2, 8, 16)
        mask = torch.ones(1, 1, 8, 8, dtype=torch.bool)
        self.assertStays(self._logs(q, q, q, mask), "attn_mask shape mismatch")

    def test_value_head_size_other_than_query_is_not_replaced(self):
        q, v = _bf16(1, 2, 1, 16), _bf16(1, 2, 256, 32)
        self.assertStays(self._logs(q, _bf16(1, 2, 256, 16), v), "Head dimension")

    def test_wide_head_that_is_not_a_power_of_2_is_not_replaced(self):
        q = _bf16(1, 2, 64, 640)
        self.assertStays(self._logs(q, q, q), "not a power of 2")

    def test_key_value_batch_1_under_batch_2_is_not_replaced(self):
        q, kv = _bf16(2, 2, 1, 16), _bf16(1, 2, 256, 16)
        self.assertStays(self._logs(q, kv, kv), "Batch dimension must match")

    def test_shared_key_value_head_without_gqa_is_not_replaced(self):
        q, kv = _bf16(1, 4, 8, 16), _bf16(1, 1, 8, 16)
        self.assertStays(self._logs(q, kv, kv), "Head counts must match")

    def test_causal_with_other_lengths_is_not_replaced(self):
        q, kv = _bf16(1, 2, 4, 16), _bf16(1, 2, 8, 16)
        self.assertStays(self._logs(q, kv, kv, is_causal=True), "Causal masking")

    def test_dropout_is_not_replaced(self):
        _require_regular_lowering_on_rocm(self)
        q = _bf16(1, 2, 8, 16)
        self.assertStays(self._logs(q, q, q, dropout_p=0.1), "dropout_p must be 0.0")

    def test_bool_mask_is_still_replaced(self):
        q = _bf16(1, 2, 8, 16)
        mask = torch.ones(1, 1, 8, 8, dtype=torch.bool)
        msgs = self._logs(q, q, q, mask)
        self.assertTrue(any("Replaced 1 nodes" in m for m in msgs), msgs)

    def assertSplitK(self, msgs):
        self.assertTrue(any("(split-K decode SDPA (L_kv=" in m for m in msgs), msgs)
        self.assertTrue(any("Replaced 1 nodes" in m for m in msgs), msgs)

    def test_masked_decode_still_uses_splitk(self):
        _require_splitk(self)
        q, kv = _bf16(1, 4, 1, 64), _bf16(1, 4, 512, 64)
        mask = torch.ones(1, 1, 1, 512, dtype=torch.bool)
        self.assertSplitK(self._logs(q, kv, kv, mask))

    def test_causal_decode_still_uses_splitk(self):
        _require_splitk(self)
        q, kv = _bf16(1, 4, 1, 64), _bf16(1, 4, 512, 64)
        self.assertSplitK(self._logs(q, kv, kv, is_causal=True))

    def test_decode_with_a_shared_key_value_head_still_uses_splitk(self):
        _require_splitk(self)
        q, kv = _bf16(1, 4, 1, 64), _bf16(1, 1, 512, 64)
        self.assertSplitK(self._logs(q, kv, kv))


class TestSDPAKernelSupportCheck(unittest.TestCase):
    """Support checks on hand-built graphs, which compile nothing."""

    def setUp(self):
        if importlib.util.find_spec("triton") is None:
            self.skipTest("Triton required")

    def _sdpa_node(self, shape, dropout_p=0.0):
        from executorch.exir.dialects._ops import ops as exir_ops
        from torch._subclasses.fake_tensor import FakeTensorMode

        graph = torch.fx.Graph()
        with FakeTensorMode():
            q = torch.empty(*shape, dtype=torch.bfloat16, device="cuda")
        inputs = []
        for name in ("q", "k", "v"):
            node = graph.placeholder(name)
            node.meta["val"] = q
            inputs.append(node)
        return graph.call_function(
            exir_ops.edge.aten.scaled_dot_product_attention.default,
            (*inputs, None, dropout_p),
        )

    def test_2d_inputs_are_not_supported(self):
        # The regular lowering of a 2D SDPA fails later in Inductor, so this
        # case cannot be exported end to end.
        from executorch.backends.cuda.triton.kernels.sdpa import plan as plan_sdpa

        node = self._sdpa_node((8, 16))
        self.assertEqual([c.name for c in plan_sdpa(node).legal()], ["inductor"])

    def test_named_inputs_are_not_supported(self):
        from executorch.backends.cuda.triton.kernels.sdpa import plan as plan_sdpa

        node = self._sdpa_node((1, 2, 8, 16))
        query, key, value = node.args[:3]
        node.args = ()
        node.kwargs = {"query": query, "key": key, "value": value}
        self.assertEqual([c.name for c in plan_sdpa(node).legal()], ["inductor"])

    def test_heads_the_kernel_takes_are_supported(self):
        # Some CI GPUs lack the shared memory to compile heads of 1024.
        from executorch.backends.cuda.triton.kernels.sdpa import plan as plan_sdpa

        for size in (192, 256, 512, 1024):
            with self.subTest(head_size=size):
                node = self._sdpa_node((1, 2, 64, size))
                plan = plan_sdpa(node)
                self.assertEqual([c.name for c in plan.legal()], ["inductor", "sdpa"])
                self.assertEqual(plan.static_choice, "sdpa")

    def test_small_heads_do_not_use_split_k(self):
        _require_splitk(self)
        # Only the standard kernel pads them to the 16 values that tl.dot needs.
        from executorch.backends.cuda.triton.kernels.sdpa import plan as plan_sdpa

        node = self._sdpa_node((1, 2, 256, 8))
        node.args[0].meta["val"] = self._sdpa_node((1, 2, 1, 8)).args[0].meta["val"]
        kernel = plan_sdpa(node).candidate("sdpa").kernel
        self.assertIs(kernel, torch.ops.triton.sdpa)

    def test_rocm_has_no_smallest_tile(self):
        from executorch.backends.cuda.triton.kernels.sdpa import _is_tile_size

        for hip, sizes in ((None, [16, 32]), ("7.0", [1, 2, 4, 8, 16, 32])):
            with self.subTest(hip=hip), mock.patch.object(torch.version, "hip", hip):
                self.assertEqual([n for n in range(40) if _is_tile_size(n)], sizes)

    def test_the_replacement_keeps_the_call_arguments(self):
        from executorch.backends.cuda.triton.replacement_pass import (
            ReplaceEdgeOpWithTritonOpPass,
        )

        node = self._sdpa_node((1, 2, 8, 16))
        node.kwargs = {"is_causal": True, "scale": 0.5}
        node.meta["val"] = node.args[0].meta["val"]
        graph = node.graph
        graph.output(node)
        args, kwargs = node.args, dict(node.kwargs)
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        ReplaceEdgeOpWithTritonOpPass()(graph_module)
        (call,) = [n for n in graph_module.graph.nodes if n.op == "call_function"]
        self.assertIs(call.target, torch.ops.triton.sdpa)
        self.assertEqual((call.args, call.kwargs), (args, kwargs))


class TestSDPAReadsViews(unittest.TestCase):
    """The strides of q, k, v and the output of ``triton::sdpa``, without their
    batch dim, on fake CUDA tensors, which compile nothing."""

    # Heads split from a third of one projection.
    SPLIT = (16, 192, 1)
    X = torch.zeros(2, 5, 192, dtype=torch.bfloat16)
    DYNAMIC = ({1: torch.export.Dim("tokens", min=2, max=64)},)

    def setUp(self):
        if importlib.util.find_spec("triton") is None:
            self.skipTest("Triton required")

    def _strides(self, attend, dynamic_shapes=None, x=X):
        from executorch.backends.aoti.passes.replace_view_copy_with_view import (
            ReplaceViewCopyWithViewPass,
        )
        from executorch.backends.cuda.tests.routing_test_utils import backend_graphs
        from executorch.backends.cuda.triton.replacement_pass import (
            ReplaceEdgeOpWithTritonOpPass,
        )

        class Model(nn.Module):
            def forward(self, x):
                return attend(x)

        graph_module = backend_graphs(
            Model, lambda: x, dynamic_shapes=dynamic_shapes, device="cpu"
        )["to_edge_transform_and_lower"]
        ReplaceViewCopyWithViewPass()(graph_module)
        ReplaceEdgeOpWithTritonOpPass()(graph_module)
        (node,) = graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.triton.sdpa
        )
        values = [n.meta["val"] for n in (*node.args[:3], node)]
        self.offsets = [t.storage_offset() for t in values[:3]]
        return [t.stride()[1:] for t in values]

    @staticmethod
    def _split(x):
        return [t.view(2, -1, 4, 16).transpose(1, 2) for t in x.chunk(3, dim=-1)]

    def test_split_heads_are_not_copied(self):
        def one_by_one(x):
            q, k, v = self._split(x)
            return k, F.scaled_dot_product_attention(q, k, v)

        def unbound(x):
            q, k, v = x.view(2, -1, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
            return F.scaled_dot_product_attention(q, k, v)

        def selected(x):
            qkv = x.view(2, -1, 3, 4, 16).permute(2, 0, 3, 1, 4)
            return F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])

        def in_steps(x):
            # The last dim has gaps until the last step.
            q, k, v = (
                t.transpose(1, 2).reshape(2, 4, 16, -1).transpose(2, 3)
                for t in x.split((64, 64, 64), dim=-1)
            )
            return F.scaled_dot_product_attention(q, k, v)

        for attend in (one_by_one, unbound, selected, in_steps):
            with self.subTest(attend=attend.__name__):
                strides = self._strides(attend, self.DYNAMIC)
                self.assertEqual(strides[:3], [self.SPLIT] * 3)
                self.assertEqual(self.offsets, [0, 64, 128])

    def test_joined_heads_are_not_copied(self):
        def joined(x):
            q, k, v = self._split(x)
            k, v = k[:, :2], v[:, :2]
            mask = x[:, None, :, :1] < x[:, None, None, :, 0]
            y = F.scaled_dot_product_attention(q, k, v, mask, enable_gqa=True)
            return y.transpose(1, 2).reshape(2, -1, 64)

        def tokens_first(x):
            # As nn.MultiheadAttention does.
            q = x.view(2, 60, 16).transpose(0, 1).view(5, 12, 2, 16)
            y = F.scaled_dot_product_attention(q, q, q)
            return y.permute(2, 0, 1, 3).reshape(2, 5, 192)

        def returned_too(x):
            y = F.scaled_dot_product_attention(*self._split(x))
            return y, y.transpose(1, 2).reshape(2, -1, 64)

        for attend, shapes, strides in (
            # The order of the query.
            (joined, self.DYNAMIC, [self.SPLIT] * 3 + [(16, 64, 1)]),
            (tokens_first, None, [(16, 960, 1)] * 4),
            # Contiguous for a reader that does not transpose.
            (returned_too, None, [self.SPLIT] * 3 + [(80, 16, 1)]),
        ):
            with self.subTest(attend=attend.__name__):
                self.assertEqual(self._strides(attend, shapes), strides)

    def test_heads_with_gaps_are_copied(self):
        def every_second_value(x):
            q, k, v = (
                t.view(2, 5, 4, 8, 2)[..., 0].transpose(1, 2)
                for t in x.chunk(3, dim=-1)
            )
            return F.scaled_dot_product_attention(q, k, v)

        self.assertEqual(self._strides(every_second_value)[:3], [(40, 8, 1)] * 3)

    def test_only_stored_tensors_are_not_copied(self):
        """Inductor computes most other tensors again for each view of them."""
        bias = torch.ones(64, dtype=torch.bfloat16)
        products = (
            lambda x, w: F.linear(x, w),
            lambda x, w: F.linear(F.layer_norm(x, (192,)), w),
            # Some vision transformers join the bias.
            lambda x, w: F.linear(x, w, torch.cat((bias, bias, bias))),
            lambda x, w: torch.addmm(w[0], x.view(10, 192), w),
        )
        others = (
            lambda x, w: F.linear(x, w) + x,
            lambda x, w: x @ w,
            lambda x, w: torch.bmm(x, w.expand(2, 192, 192)),
            # A width of 196, a matrix as the bias, a slice as the input.
            lambda x, w: F.linear(x, torch.cat((w, w[:4])))[..., :192],
            lambda x, w: F.linear(x, w, x[0] + 1),
            lambda x, w: F.linear(torch.cat((x, x), 1)[:, 1:6], w),
        )
        copies = (80, 16, 1)
        cases = [(f, self.X, self.SPLIT) for f in products]
        cases += [(f, self.X, copies) for f in others]
        permuted = self.X.mT.contiguous().mT
        cases.append((products[0], permuted, copies))
        for i, (project, x, strides) in enumerate(cases):

            def attend(x, project=project):
                # The weight can be computed too, as with a merged LoRA branch.
                projection = project(x, x[0].T @ x[0] + 1)
                return F.scaled_dot_product_attention(*self._split(projection))

            with self.subTest(case=i):
                self.assertEqual(self._strides(attend, x=x)[:3], [strides] * 3)

    def test_arguments_given_by_name_count(self):
        """``exir.load`` gives a bias and the dim of a slice by name."""
        from executorch.backends.cuda.triton.routing import _as_views, _is_stored
        from executorch.exir.dialects._ops import ops as exir_ops

        graph = torch.fx.Graph()
        x, bias = graph.placeholder("x"), graph.placeholder("bias")
        column = graph.call_function(exir_ops.edge.aten.select.int, (x, 1, 0))
        x.meta["val"] = torch.zeros(64, 64)
        bias.meta["val"] = column.meta["val"] = torch.zeros(64)
        for vector, stored in ((bias, True), (column, False)):
            product = graph.call_function(
                exir_ops.edge.aten.linear.default, (x, x), {"bias": vector}
            )
            product.meta["val"] = torch.zeros(64, 64)
            with self.subTest(bias=vector.name):
                self.assertEqual(_is_stored(product), stored)
        half = graph.call_function(
            exir_ops.edge.aten.slice.Tensor, (x,), {"dim": 1, "end": 32}
        )
        self.assertIs(_as_views(half), half)

    def test_heads_of_a_data_dependent_length_are_copied(self):
        """Inductor cannot prove that their strides are those of the input."""
        from executorch.backends.cuda.triton.routing import _as_views
        from executorch.exir.dialects._ops import ops as exir_ops
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        with FakeTensorMode(shape_env=ShapeEnv()):
            tokens = torch.ones(5).nonzero().shape[0]
            x.meta["val"] = torch.empty(2, tokens, 192)
            q = graph.call_function(exir_ops.edge.aten.slice.Tensor, (x, 2, 0, 64))
            self.assertIs(_as_views(q), q)

    def test_views_with_large_offsets_stay_copies(self):
        """The kernels compute offsets in int32."""

        def attend(x):
            return F.scaled_dot_product_attention(*self._split(x))

        copies = (80, 16, 1)
        # 2 batches of these many tokens, 192 values each, are just under 2**31.
        most = 2**31 // 384
        for dim, strides in (
            (torch.export.Dim("tokens", min=2, max=most), self.SPLIT),
            (torch.export.Dim("tokens", min=2, max=most + 1), copies),
            (torch.export.Dim.AUTO, copies),  # Without a maximum.
        ):
            with self.subTest(dim=dim):
                self.assertEqual(self._strides(attend, ({1: dim},))[:3], [strides] * 3)


if __name__ == "__main__":
    unittest.main()
