# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for cuda_packers.py.

Tests the public API contract: after packing, modules produce correct
output via F.linear / nn.Embedding at various batch sizes and configs.
"""

import os
import tempfile
import unittest

# Register Int4/Int8 F.linear dispatch before any test uses it
import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
import torch
import torch.nn as nn
from executorch.backends.cuda.dp4a_planar_int6_tensor import (
    _encode_int8_per_super,
    CudaDp4aPlanarInt6Tensor,
    pack_int6,
    unpack_int6,
)
from executorch.examples.models.gemma4_31b.cuda_packers import (
    convert_quantized_tensors_for_cuda,
    pack_embedding_for_cuda,
    pack_linear_for_cuda,
)
from executorch.extension.llm.export.load import (
    assign_one,
    assign_state_dict,
    load_checkpoint,
)
from executorch.extension.llm.export.quant.convert import to_exportable
from executorch.extension.llm.export.quant.quantize import quantize_weight
from executorch.extension.llm.export.quant.recipe import QuantConfig
from safetensors.torch import save_file
from torchao.prototype.safetensors.safetensors_support import flatten_tensor_state_dict


def _require_cuda(tc: unittest.TestCase) -> None:
    if not torch.cuda.is_available():
        tc.skipTest("CUDA required")


class TestPackLinearInt4(unittest.TestCase):
    """pack_linear_for_cuda with INT4 weights produces correct F.linear output."""

    def setUp(self):
        _require_cuda(self)
        torch.manual_seed(0)
        self.weight = torch.randn(256, 1024, dtype=torch.bfloat16)

    def _pack(self, symmetric=False, group_size=32):
        config = QuantConfig(
            bits=4, group_size=group_size, symmetric=symmetric, method="min_max"
        )
        q = to_exportable("weight", quantize_weight(self.weight, config))
        module = nn.Linear(1024, 256, bias=False)
        pack_linear_for_cuda(module, {"weight": q})
        module.cuda()
        return module

    def test_shape_preserved(self):
        module = self._pack()
        self.assertEqual(module.weight.shape, torch.Size([256, 1024]))

    def test_asymmetric_decode(self):
        module = self._pack(symmetric=False)
        x = torch.randn(1, 1024, dtype=torch.bfloat16, device="cuda")
        ref = torch.nn.functional.linear(x, self.weight.cuda())
        out = module(x)
        rel_error = (out.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        self.assertLess(rel_error.item(), 0.15)

    def test_symmetric_decode(self):
        module = self._pack(symmetric=True)
        x = torch.randn(1, 1024, dtype=torch.bfloat16, device="cuda")
        ref = torch.nn.functional.linear(x, self.weight.cuda())
        out = module(x)
        rel_error = (out.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        self.assertLess(rel_error.item(), 0.15)

    def test_prefill_batch(self):
        module = self._pack(symmetric=False)
        x = torch.randn(64, 1024, dtype=torch.bfloat16, device="cuda")
        ref = torch.nn.functional.linear(x, self.weight.cuda())
        out = module(x)
        rel_error = (out.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        self.assertLess(rel_error.item(), 0.15)

    def test_different_group_sizes(self):
        for gs in (32, 64, 128):
            with self.subTest(group_size=gs):
                module = self._pack(group_size=gs)
                x = torch.randn(1, 1024, dtype=torch.bfloat16, device="cuda")
                ref = torch.nn.functional.linear(x, self.weight.cuda())
                out = module(x)
                rel_error = (
                    out.float() - ref.float()
                ).abs().mean() / ref.float().abs().mean()
                self.assertLess(rel_error.item(), 0.15)


class TestPackLinearInt8(unittest.TestCase):
    """pack_linear_for_cuda with INT8 weights produces correct F.linear output."""

    def setUp(self):
        _require_cuda(self)

    def test_matmul_correct(self):
        torch.manual_seed(0)
        weight = torch.randn(256, 128, dtype=torch.bfloat16)
        x = torch.randn(1, 128, dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(x.cuda(), weight.cuda())

        config = QuantConfig(bits=8, group_size=32, symmetric=True, method="min_max")
        q = quantize_weight(weight, config)
        module = nn.Linear(128, 256, bias=False)
        pack_linear_for_cuda(module, {"weight": q})
        module.cuda()
        out = module(x.cuda())

        rel_error = (out.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        self.assertLess(rel_error.item(), 0.02)

    def test_unsupported_type_raises(self):
        module = nn.Linear(64, 32, bias=False)
        with self.assertRaises(ValueError):
            pack_linear_for_cuda(module, {"weight": torch.randn(32, 64)})


class TestPackLinearGGUF(unittest.TestCase):
    def test_preserves_q4_1_and_q8_0_blocks(self):
        from executorch.extension.llm.export.gguf import ExportableGGUFTensor

        for ggml_type, block_bytes in (("q4_1", 20), ("q8_0", 34)):
            with self.subTest(ggml_type=ggml_type):
                raw = torch.arange(4 * block_bytes, dtype=torch.uint8).reshape(2, -1)
                weight = ExportableGGUFTensor.from_raw(raw, ggml_type)
                linear = nn.Linear(64, 2, bias=False)
                linear.weight = nn.Parameter(weight, requires_grad=False)
                convert_quantized_tensors_for_cuda(linear)
                self.assertIsInstance(linear.weight, ExportableGGUFTensor)
                self.assertEqual(linear.weight.ggml_type, ggml_type)
                self.assertEqual(linear.weight.raw.data_ptr(), raw.data_ptr())

    def test_rejects_large_q4_1_and_q8_0_weights(self):
        from executorch.extension.llm.export.gguf import ExportableGGUFTensor

        for ggml_type, block_bytes in (("q4_1", 20), ("q8_0", 34)):
            with self.subTest(ggml_type=ggml_type):
                raw = torch.empty(
                    4097, 256 * block_bytes, dtype=torch.uint8, device="meta"
                )
                weight = ExportableGGUFTensor.from_raw(raw, ggml_type)
                linear = nn.Linear(8192, 4097, bias=False, device="meta")
                linear.weight = nn.Parameter(weight, requires_grad=False)
                with self.assertRaisesRegex(ValueError, "at most 64 MiB"):
                    convert_quantized_tensors_for_cuda(linear)


class TestPackLinearInt6(unittest.TestCase):
    """pack_linear_for_cuda converts a native Q6_K ExportableGGUFTensor (the
    gguf_loader output) into a CudaDp4aPlanarInt6Tensor.

    The pack/unpack round-trip is lossless and dequantize() == q * scale (no
    CUDA required); the F.linear correctness check is CUDA-only. A genuine INT8
    IntxUnpackedToInt8Tensor is left on the int8 path.
    """

    def setUp(self):
        torch.manual_seed(0)

    def _make_int6(self, N, K, gs=16):
        q = torch.randint(-32, 32, (N, K), dtype=torch.int8)
        scale = (torch.rand(N, K // gs) * 0.1 + 0.01).to(torch.bfloat16)
        ql, qh = pack_int6(q)
        # The tensor stores int8 scale *codes* + a per-256-super-block [N, K/256]
        # fp16 step (scale = code * step[:, g // (256 // gs)]); encode here and
        # return the effective scale so the reference dequant matches the kernel.
        scale_codes, steps = _encode_int8_per_super(scale.float(), gs)
        n_super = steps.shape[1]
        gps = (K // gs) // n_super
        step_g = steps.to(torch.bfloat16).repeat_interleave(gps, dim=1)
        eff_scale = (scale_codes.to(torch.bfloat16) * step_g).to(torch.bfloat16)
        t = CudaDp4aPlanarInt6Tensor(
            ql, qh, scale_codes, steps, [1, gs], torch.Size([N, K])
        )
        return t, q, eff_scale

    def _make_q6k_gguf(self, N, nb=1):
        """Build a synthetic q6_k ExportableGGUFTensor (see test_gguf.py).

        ``K = nb * 256``; fixed non-zero sub-scales + a small super-block scale
        keep dequantized magnitudes O(1).
        """
        from executorch.extension.llm.export.gguf import (
            _Q6_K_BLOCK_BYTES,
            ExportableGGUFTensor,
        )

        g = torch.Generator().manual_seed(0)
        blk = torch.randint(
            0, 256, (N * nb, _Q6_K_BLOCK_BYTES), dtype=torch.uint8, generator=g
        )
        blk[:, 192:208] = 0x10  # fixed non-zero int8 sub-scales
        blk[:, 208:210] = torch.tensor([0.01], dtype=torch.float16).view(
            torch.uint8
        )  # super-block scale d
        raw = blk.reshape(N, nb * _Q6_K_BLOCK_BYTES)
        return ExportableGGUFTensor.from_raw(raw, "q6_k")

    def test_pack_unpack_roundtrip(self):
        q = torch.randint(-32, 32, (64, 128), dtype=torch.int8)
        ql, qh = pack_int6(q)
        self.assertEqual(tuple(ql.shape), (64, 64))  # [N, K/2]
        self.assertEqual(tuple(qh.shape), (64, 32))  # [N, K/4]
        q_rt = unpack_int6(ql, qh, 64, 128).to(torch.int8)
        self.assertTrue(torch.equal(q_rt, q))

    def test_dequantize_equals_q_scale(self):
        t, q, scale = self._make_int6(32, 256, gs=16)
        ref = q.to(torch.bfloat16) * scale.to(torch.bfloat16).repeat_interleave(
            16, dim=-1
        )
        self.assertTrue(torch.equal(t.dequantize(), ref))

    def test_pack_linear_converts_q6k(self):
        gt = self._make_q6k_gguf(32, nb=1)  # (32, 256)
        with torch.device("meta"):
            module = nn.Linear(256, 32, bias=False)
        pack_linear_for_cuda(module, {"weight": gt})
        self.assertIsInstance(module.weight.data, CudaDp4aPlanarInt6Tensor)
        self.assertEqual(module.weight.shape, torch.Size([32, 256]))

    def test_pack_linear_real_int8_passthrough(self):
        """A genuine INT8 weight (wide groups, full range) is NOT repacked."""
        from torchao.quantization import IntxUnpackedToInt8Tensor

        q = torch.randint(-128, 128, (32, 128), dtype=torch.int8)
        scale = (torch.rand(32, 128 // 32) * 0.1 + 0.01).to(torch.bfloat16)
        zero = torch.zeros(32, 128 // 32, dtype=torch.int8)
        t = IntxUnpackedToInt8Tensor(
            qdata=q,
            scale=scale,
            zero_point=zero,
            target_dtype=torch.int8,
            block_size=(1, 32),
            dtype=torch.bfloat16,
            activation_quantization=None,
        )
        with torch.device("meta"):
            module = nn.Linear(128, 32, bias=False)
        pack_linear_for_cuda(module, {"weight": t})
        self.assertIsInstance(module.weight.data, IntxUnpackedToInt8Tensor)

    def test_matmul_correct(self):
        _require_cuda(self)
        gt = self._make_q6k_gguf(256, nb=1)  # (256, 256)
        intx = gt.to_intx_unpacked_to_int8_tensor(scale_dtype=torch.bfloat16)
        q, scale = intx.qdata, intx.scale
        module = nn.Linear(256, 256, bias=False)
        pack_linear_for_cuda(module, {"weight": gt})
        self.assertIsInstance(module.weight.data, CudaDp4aPlanarInt6Tensor)
        module.cuda()
        x = torch.randn(1, 256, dtype=torch.bfloat16, device="cuda")
        w_ref = (
            q.to(torch.bfloat16)
            * scale.to(torch.bfloat16).repeat_interleave(16, dim=-1)
        ).cuda()
        ref = torch.nn.functional.linear(x, w_ref)
        out = module(x)
        rel_error = (out.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        self.assertLess(rel_error.item(), 0.02)

    def test_e2e_q6k_export_lower_decode(self):
        """Q6_K -> pack -> export + CUDA lower -> run, vs the Q6_K dequant reference.

        Builds a synthetic Q6_K ExportableGGUFTensor, packs it into a
        CudaDp4aPlanarInt6Tensor, exports a decode-shaped (M=1) nn.Linear, and
        asserts:
          * the exported graph captured ``triton.int6_quantized_gemm_m1`` (the
            decode op chosen for M=1),
          * lowering through the CUDA backend produces an ``executorch_call_delegate``,
          * running the exported graph matches the Q6_K dequant reference.

        The lowered .pte is not executed here (that needs the built CUDA
        runtime); the eager exported graph already exercises the int6 decode op
        through its Triton kernel.
        """
        _require_cuda(self)
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
        from torch.export import export

        gt = self._make_q6k_gguf(64, nb=1)  # (64, 256)
        # Reference: the shared Q6_K int8 decode, dequantized (w = q * scale).
        intx = gt.to_intx_unpacked_to_int8_tensor(scale_dtype=torch.bfloat16)
        w_ref = (
            intx.qdata.to(torch.bfloat16)
            * intx.scale.to(torch.bfloat16).repeat_interleave(16, dim=-1)
        ).cuda()

        module = nn.Linear(256, 64, bias=False)
        pack_linear_for_cuda(module, {"weight": gt})
        self.assertIsInstance(module.weight.data, CudaDp4aPlanarInt6Tensor)
        module = module.cuda().eval()

        x = torch.randn(1, 256, dtype=torch.bfloat16, device="cuda")  # decode M=1
        with torch.no_grad():
            ep = export(module, (x,), strict=True)

        # The decode (M<=4) path must capture the int6 decode Triton op.
        targets = [str(n.target) for n in ep.graph.nodes if n.op == "call_function"]
        self.assertTrue(
            any("int6_quantized_gemm_m1" in t for t in targets),
            f"int6_quantized_gemm_m1 not found in exported graph: {targets}",
        )

        # Run the exported graph and compare against the Q6_K dequant reference.
        with torch.no_grad():
            out = ep.module()(x)
        ref = torch.nn.functional.linear(x, w_ref)
        rel_error = (out.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        self.assertLess(rel_error.item(), 0.02)

        # Lower through the CUDA backend: the int6 weight + decode op must land in
        # an executorch_call_delegate.
        lowered = to_edge_transform_and_lower(
            ep,
            partitioner=[
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("forward")]
                )
            ],
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, _skip_dim_order=True
            ),
        )
        lowered_ep = lowered.exported_program()
        self.assertTrue(
            any(
                n.op == "call_function" and "executorch_call_delegate" in str(n.target)
                for n in lowered_ep.graph.nodes
            ),
            "CUDA lowering produced no delegate call",
        )


class TestPackEmbedding(unittest.TestCase):
    """pack_embedding_for_cuda with INT8 per-axis weights."""

    def setUp(self):
        _require_cuda(self)

    def test_gather_correct(self):
        torch.manual_seed(0)
        weight = torch.randn(1000, 64, dtype=torch.bfloat16)
        ids = torch.tensor([0, 1, 42, 500, 999])
        ref = weight[ids]

        config = QuantConfig(bits=8, group_size=64, symmetric=True, method="min_max")
        q = quantize_weight(weight, config)
        module = nn.Embedding(1000, 64)
        pack_embedding_for_cuda(module, {"weight": q})
        module.cuda()
        out = module(ids.cuda())

        rel_error = (
            out.cpu().float() - ref.float()
        ).abs().mean() / ref.float().abs().mean()
        self.assertLess(rel_error.item(), 0.02)

    def test_rejects_4bit(self):
        config = QuantConfig(bits=4, group_size=32, symmetric=True, method="min_max")
        q = quantize_weight(torch.randn(100, 64, dtype=torch.bfloat16), config)
        module = nn.Embedding(100, 64)
        with self.assertRaises(ValueError):
            pack_embedding_for_cuda(module, {"weight": q})


class TestPackModel(unittest.TestCase):
    """assign_state_dict + convert_quantized_tensors_for_cuda over a whole model."""

    def setUp(self):
        _require_cuda(self)

    def test_mixed_precision(self):
        torch.manual_seed(0)
        w4 = torch.randn(64, 256, dtype=torch.bfloat16)
        w8 = torch.randn(64, 256, dtype=torch.bfloat16)
        q4 = to_exportable(
            "q_proj.weight",
            quantize_weight(
                w4,
                QuantConfig(bits=4, group_size=32, symmetric=False, method="min_max"),
            ),
        )
        q8 = quantize_weight(
            w8,
            QuantConfig(bits=8, group_size=32, symmetric=True, method="min_max"),
        )
        with torch.device("meta"):
            model = nn.ModuleDict(
                {
                    "q_proj": nn.Linear(256, 64, bias=False),
                    "v_proj": nn.Linear(256, 64, bias=False),
                }
            )
        assign_state_dict(model, {"q_proj.weight": q4, "v_proj.weight": q8})
        convert_quantized_tensors_for_cuda(model)
        model.cuda()
        x = torch.randn(1, 256, dtype=torch.bfloat16, device="cuda")

        ref4 = torch.nn.functional.linear(x, w4.cuda())
        out4 = model.q_proj(x)
        self.assertLess(
            (out4.float() - ref4.float()).abs().mean().item()
            / ref4.float().abs().mean().item(),
            0.15,
        )

        ref8 = torch.nn.functional.linear(x, w8.cuda())
        out8 = model.v_proj(x)
        self.assertLess(
            (out8.float() - ref8.float()).abs().mean().item()
            / ref8.float().abs().mean().item(),
            0.02,
        )

    def test_load_checkpoint_from_disk(self):
        torch.manual_seed(0)
        weight = torch.randn(64, 256, dtype=torch.bfloat16)
        config = QuantConfig(bits=4, group_size=32, symmetric=False, method="min_max")
        q = quantize_weight(weight, config)

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.safetensors")
            state = {
                "proj.weight": q,
                "norm.weight": torch.randn(64, dtype=torch.bfloat16),
            }
            td, md = flatten_tensor_state_dict(state)
            save_file(td, path, metadata=md)

            with torch.device("meta"):
                model = nn.ModuleDict(
                    {
                        "proj": nn.Linear(256, 64, bias=False),
                        "norm": nn.LayerNorm(64, bias=False),
                    }
                )
            load_checkpoint(path, model)
            convert_quantized_tensors_for_cuda(model)

        self.assertEqual(model.proj.weight.shape, torch.Size([64, 256]))
        self.assertEqual(model.norm.weight.shape, torch.Size([64]))

        model.proj.cuda()
        x = torch.randn(1, 256, dtype=torch.bfloat16, device="cuda")
        ref = torch.nn.functional.linear(x, weight.cuda())
        out = model.proj(x)
        rel_error = (out.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        self.assertLess(rel_error.item(), 0.15)


class TestAssignAndPass(unittest.TestCase):
    """assign_one / the CUDA pass on CPU (no matmul; no CUDA required)."""

    def test_assign_one_quantized_then_pass(self):
        from executorch.backends.cuda.coalesced_int4_tensor import (
            CudaCoalescedInt4Tensor,
        )

        config = QuantConfig(bits=4, group_size=32, symmetric=False, method="min_max")
        q = quantize_weight(torch.randn(64, 256, dtype=torch.bfloat16), config)
        with torch.device("meta"):
            model = nn.ModuleDict({"proj": nn.Linear(256, 64, bias=False)})
        assign_one(model, "proj.weight", to_exportable("proj.weight", q))
        self.assertNotEqual(model.proj.weight.device.type, "meta")
        convert_quantized_tensors_for_cuda(model)
        self.assertIsInstance(model.proj.weight.data, CudaCoalescedInt4Tensor)

    def test_assign_one_plain_tensor(self):
        with torch.device("meta"):
            model = nn.ModuleDict({"norm": nn.LayerNorm(64, bias=False)})
        assign_one(model, "norm.weight", torch.randn(64, dtype=torch.bfloat16))
        self.assertEqual(model.norm.weight.dtype, torch.bfloat16)


class TestPackErrorPaths(unittest.TestCase):

    def test_unsupported_module_type(self):
        class CustomModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(32, 64))

        config = QuantConfig(bits=4, group_size=32, symmetric=False, method="min_max")
        q = quantize_weight(torch.randn(32, 64, dtype=torch.bfloat16), config)

        with torch.device("meta"):
            model = nn.ModuleDict({"custom": CustomModule()})
        assign_state_dict(model, {"custom.weight": q})
        with self.assertRaises(ValueError) as ctx:
            convert_quantized_tensors_for_cuda(model)
        self.assertIn("CustomModule", str(ctx.exception))

    def test_missing_weight_detected(self):
        config = QuantConfig(bits=4, group_size=32, symmetric=False, method="min_max")
        q = quantize_weight(torch.randn(32, 256, dtype=torch.bfloat16), config)

        with torch.device("meta"):
            model = nn.ModuleDict(
                {
                    "a": nn.Linear(256, 32, bias=False),
                    "b": nn.Linear(256, 32, bias=False),
                }
            )
        with self.assertRaises(RuntimeError) as ctx:
            assign_state_dict(model, {"a.weight": q})
        self.assertIn("b.weight", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
