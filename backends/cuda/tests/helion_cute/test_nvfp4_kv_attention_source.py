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
and the pool's flat rows. Both need a Helion with the plan
(``helion._compiler.cute.nvfp4_pool_attention``, ``nvfp4_pool_attention_sm120`` before the
plan's rename) and its varlen spelling, and skip without them.
"""

import ast
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

if importlib.util.find_spec("helion") is None:
    raise unittest.SkipTest("Helion is not installed")

from executorch.backends.cuda.helion.kernels import nvfp4_kv_attention  # noqa: E402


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


@unittest.skipUnless(_helion_nvfp4(), "needs Helion's NVFP4-KV attention plan")
class TestNvfp4KvAttentionSource(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
