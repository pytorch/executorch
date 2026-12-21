# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""ExecuTorch's copy of Helion's NVFP4-KV prefill attention source in its varlen spelling (``kernels/nvfp4_kv_attention.py``).

The copy must stay Helion's source, which Helion's CuTe lowering proves op for op: its
tensor-only module source parses to Helion's (formatting aside), and, bound for a
modelled RTX 5090 (CPU only), takes Helion's BF16-KV attention plan in its NVFP4
mode, on the position arguments of a runtime's ``seq_info`` (its columns, strided views)
and the pool's flat rows. The Buck source checkout can predate varlen attention;
there we still compare the decoder helpers. A packaged Helion must have the full
NVFP4 varlen plan. OSS CPU and ROCm jobs without Helion collect neither class.
"""

import ast
import importlib.metadata
import importlib.util
import inspect
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

_HAS_HELION = importlib.util.find_spec("helion") is not None
if _HAS_HELION:
    from executorch.backends.cuda.helion.kernels import nvfp4_kv_attention


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _helion_nvfp4() -> bool:
    if not (
        _has_module("helion._compiler.cute.nvfp4_pool_attention")
        or _has_module("helion._compiler.cute.nvfp4_pool_attention_sm120")
    ):
        return False
    from helion._testing import nvfp4_pool_attention

    return hasattr(nvfp4_pool_attention, "nvfp4_pool_varlen_prefill_attention")


def _pre_varlen_checkout() -> bool:
    try:
        importlib.metadata.distribution("helion")
    except importlib.metadata.PackageNotFoundError:
        # The internal source tree may not yet have the BF16 varlen API.
        from helion._testing import bf16_kv_attention

        return not hasattr(bf16_kv_attention, "varlen_arguments")
    return False


class TestNvfp4DecoderSource(unittest.TestCase):
    def test_decoder_matches_helion(self) -> None:
        from helion._testing import nvfp4_pool_attention

        for name in ("e2m1_value", "nvfp4_tile"):
            with self.subTest(helper=name):
                ours = inspect.getsource(getattr(nvfp4_kv_attention, name))
                theirs = inspect.getsource(getattr(nvfp4_pool_attention, name))
                self.assertEqual(ast.dump(ast.parse(ours)), ast.dump(ast.parse(theirs)))


class TestNvfp4KvAttentionSource(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(
            _helion_nvfp4(),
            "this Helion lacks the plan's NVFP4 mode (helion._compiler.cute."
            "nvfp4_pool_attention) or its varlen spelling "
            "(nvfp4_pool_varlen_prefill_attention)",
        )

    def test_module_source_is_helions(self) -> None:
        from helion._testing.nvfp4_pool_attention import (
            nvfp4_pool_prefill_attention_module_source as helion_source,
            nvfp4_pool_varlen_prefill_attention,
        )

        scale = 1.0 / math.sqrt(128)
        ours = nvfp4_kv_attention.nvfp4_pool_varlen_prefill_attention_module_source(
            scale
        )
        theirs = helion_source(scale, nvfp4_pool_varlen_prefill_attention)
        self.assertEqual(ast.dump(ast.parse(ours)), ast.dump(ast.parse(theirs)))

    def test_tensor_only_form_takes_the_nvfp4_plan(self) -> None:
        import helion
        from helion._testing.bf16_kv_attention import varlen_arguments
        from helion._testing.cute_dense_tcgen05 import wrapper_plans
        from helion._testing.cute_sm120 import sm120_render_target
        from helion._testing.nvfp4_pool_attention import nvfp4_pool_attention_args

        path = Path(tempfile.mkdtemp()) / "et_nvfp4_kv_attention_module.py"
        path.write_text(
            nvfp4_kv_attention.nvfp4_pool_varlen_prefill_attention_module_source(0.125)
        )
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        kernel = helion.kernel(
            module.nvfp4_pool_varlen_prefill_attention,
            backend="cute",
            static_shapes=False,
            autotune_effort="none",
        )
        q, k, v, seq_info = nvfp4_pool_attention_args(
            512,
            4000,
            4096,
            columns=3,
            segments=8,
            packing=[(0, 300, 1, 4000), (300, 212, 2, 212)],
            scale=0.125,
        )[:4]
        # the pool's flat rows, and seq_info's columns at a row stride of 3
        args = (
            q,
            k.view(-1, *k.shape[2:]),
            v.view(-1, *v.shape[2:]),
            *varlen_arguments(seq_info, 3),
        )
        with sm120_render_target():
            bound = kernel._bind_isolated(args)
            source = bound.to_code(bound.config_spec.default_config())
        # the plan's kind, bf16_kv_attention_sm120 before the plan's rename
        (plan,) = [
            p
            for p in wrapper_plans(source)
            if p["kind"] in ("bf16_kv_attention", "bf16_kv_attention_sm120")
        ]
        self.assertEqual(plan["kv_format"], 2)
        self.assertIsNone(plan["lq"])
        self.assertEqual(plan["scale"], 0.125 * 1.4426950408889634)
        self.assertIsInstance(args[1], torch.Tensor)


if not _HAS_HELION:
    del TestNvfp4DecoderSource
if not _HAS_HELION or _pre_varlen_checkout():
    del TestNvfp4KvAttentionSource


if __name__ == "__main__":
    unittest.main()
