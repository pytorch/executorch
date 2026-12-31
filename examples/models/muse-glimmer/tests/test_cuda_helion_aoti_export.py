# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end CUDA exports of programs whose prefill attention runs on Helion's
BF16-KV attention plan, through the CUDA backend's AOTInductor compile.

The swap-plan tests (``test_cuda_helion_swap_plan.py``) stop before the CUDA
backend compiles, and the attention-swap tests lower the swapped program and
run it eagerly: neither packages it with AOTInductor, whose compile refuses a
method that needs a fallback kernel ExecuTorch's CUDA shims do not provide
(``backends/aoti/aoti_backend.py``). Each test exports the tiny Muse Glimmer
(Muse Glimmer's attention geometry: 32 q / 2 kv heads of 128, three sliding
layers of window 2048 per global layer) with the swap on in its strict mode
through ``export_cuda_batching``, in a spawned process of its own as a real
export runs, and checks that the export writes its program and that every
attention layer of the dynamic prefill swapped: BF16 KV over one sequence and
16 (muse-inference's configuration), 16 sequences over q4_gs32_zpf16 KV (the
global layer keeps ``sdpa_varlen``, by design), one sequence over q4_gs32_zpf16
KV (the global layer over ``triton::kv_scratch``'s BF16 scratch), and NVFP4 KV
over one sequence (the global layer over the BF16 scratch) and 16 (the global
layer on the plan's NVFP4 mode). They need an SM120
GPU and Helion with the plan; each export takes a few minutes.
"""

import dataclasses
import importlib.util
import logging
import multiprocessing
import os
import re
import tempfile
import traceback
import unittest
from concurrent.futures import ProcessPoolExecutor

import torch

if importlib.util.find_spec("triton") is None:
    raise unittest.SkipTest("the CUDA export's passes need Triton")

from executorch.backends.cuda.helion import helion_attention_swap  # noqa: E402
from executorch.backends.cuda.triton.kernels.sdpa import (  # noqa: E402
    AUTOTUNE_MAX_KV_LEN,
)
from executorch.examples.models.muse_glimmer.export.export_solo import (  # noqa: E402
    export_cuda_batching,
)
from executorch.examples.models.muse_glimmer.model.model import (  # noqa: E402
    MuseGlimmerConfig,
    MuseGlimmerModel,
)

MAX_SEQ_LEN = 8192
# a dynamic prefill step reaches every layer kind's route (an SM89 global
# layer's from 513 rows)
MAX_STEP_TOKENS = 1024

CONFIG = MuseGlimmerConfig(
    dim=256,
    n_layers=4,
    n_heads=32,
    n_kv_heads=2,
    head_dim=128,
    ffn_dim_multiplier=2.0,
    vocab_size=256,
    norm_eps=1e-5,
    rope_theta=500_000.0,
    use_qk_norm=True,
    use_attn_o_gate=True,
    output_soft_cap_temp=20.0,
    global_attn_cfg="[2048,2048,2048,0]",
    every_n_layers_nope=4,
    normalize_tok_embeddings=True,
    output_multiplier=0.19611613513,
    post_norm_eps=1e-8,
    max_seq_len=MAX_SEQ_LEN,
)


def _gpu_with_helion(*capabilities: tuple[int, int]) -> bool:
    """A GPU of one of ``capabilities`` and a Helion whose segmented plan serves
    it."""
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() in capabilities
        and importlib.util.find_spec("helion") is not None
        and helion_attention_swap.missing_helion_plan(
            segmented=True, capability=torch.cuda.get_device_capability()
        )
        is None
    )


class _Messages(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _export_in_this_process(
    max_kv_seqs: int, kv_cache_dtype: str, max_seq_len: int = MAX_SEQ_LEN
) -> tuple[list[str], str | None]:
    """Export the tiny model with the swap on (``helion_attention``: ON and
    strict on its second prefill method) through the CUDA backend's
    AOTInductor compile, in a process of its own: AOTInductor keeps a
    per-process table of the Triton kernels it compiled, keyed by kernel name,
    which two programs reuse for different kernels. Returns the swap's log
    lines and None, or the export's traceback."""
    handler = _Messages()
    helion_attention_swap.logger.addHandler(handler)
    helion_attention_swap.logger.setLevel(logging.INFO)
    torch.manual_seed(0)
    config = dataclasses.replace(CONFIG, max_seq_len=max_seq_len)
    model = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    model.activation_dtype = torch.bfloat16
    try:
        with tempfile.TemporaryDirectory() as out:
            export_cuda_batching(
                model,
                config,
                out,
                max_step_tokens=MAX_STEP_TOKENS,
                max_cells=MAX_STEP_TOKENS + 1,
                forward_sizes=(1, 4),
                device_sampling=False,
                kv_layout="sequence",
                max_kv_seqs=max_kv_seqs,
                kv_cache_dtype=kv_cache_dtype,
                helion_attention=True,
            )
            if os.path.getsize(os.path.join(out, "model.pte")) == 0:
                return handler.messages, "the export wrote an empty model.pte"
    except Exception:
        return handler.messages, traceback.format_exc()
    return handler.messages, None


def _packed_with_helion() -> bool:
    return _gpu_with_helion((10, 0), (10, 3), (12, 0))


@unittest.skipUnless(
    _gpu_with_helion((10, 0), (10, 3), (12, 0), (8, 9)),
    "needs an SM100, SM103, SM120 or SM89 GPU and Helion's plan",
)
class HelionAttentionAotiExportTest(unittest.TestCase):
    def _export(
        self, max_kv_seqs: int, kv_cache_dtype: str, max_seq_len: int = MAX_SEQ_LEN
    ) -> dict[str, int]:
        """``_export_in_this_process`` in a fresh process; the swap's counts per
        kind (its log line) of an export that wrote its program."""
        with ProcessPoolExecutor(
            1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            messages, error = pool.submit(
                _export_in_this_process, max_kv_seqs, kv_cache_dtype, max_seq_len
            ).result()
        if error is not None:
            self.fail(f"the export failed:\n{error}")
        (line,) = [
            m.group(1)
            for message in messages
            if (m := re.search(r"helion_attention_swap: ([a-z0-9_=, ]+)$", message))
        ]
        return {
            kind: int(n) for kind, n in (part.split("=") for part in line.split(", "))
        }

    def test_bf16_kv_of_16_sequences(self) -> None:
        self.assertEqual(self._export(16, "bf16"), {"global": 1, "sliding": 3})

    def test_q4_kv_of_16_sequences(self) -> None:
        # the sliding layers keep BF16 storage; the global layer's q4 storage
        # keeps sdpa_varlen, by design (kv_scratch decodes one sequence)
        self.assertEqual(self._export(16, "q4_gs32_zpf16"), {"sliding": 3})

    def test_bf16_kv_of_one_sequence(self) -> None:
        self.assertEqual(self._export(1, "bf16"), {"global": 1, "sliding": 3})

    def test_q4_kv_of_one_sequence(self) -> None:
        self.assertEqual(
            self._export(1, "q4_gs32_zpf16"),
            {"global_q4": 1, "sliding": 3},
        )

    def test_nvfp4_kv_of_one_sequence(self) -> None:
        # the global layer's NVFP4 storage over triton::kv_scratch's BF16
        # scratch; the sliding layers keep BF16 storage
        self.assertEqual(
            self._export(1, "nvfp4"),
            {"global_nvfp4": 1, "sliding": 3},
        )

    def test_nvfp4_kv_of_one_sequence_past_the_autotune_rows(self) -> None:
        # a global layer's storage of more rows than the compile autotunes over
        # (AUTOTUNE_MAX_KV_LEN): both branches of the swap's torch.cond read it
        # through a branch input, which the bounded autotune storage serves as
        # the storage (cuda_backend._branch_input_storage), not as a copy of it
        self.assertEqual(
            self._export(1, "nvfp4", max_seq_len=2 * AUTOTUNE_MAX_KV_LEN),
            {"global_nvfp4": 1, "sliding": 3},
        )

    @unittest.skipUnless(_gpu_with_helion((8, 9)), "needs an SM89 GPU")
    def test_nvfp4_kv_of_16_sequences_on_sm89(self) -> None:
        # the plan's NVFP4 mode decodes with an sm_100 instruction: on SM89 the
        # global layer keeps sdpa_varlen, by design, and the strict export still
        # writes its program
        self.assertEqual(self._export(16, "nvfp4"), {"sliding": 3})

    @unittest.skipUnless(
        _packed_with_helion()
        and helion_attention_swap.missing_nvfp4_plan(torch.cuda.get_device_capability())
        is None,
        "needs Helion's NVFP4-KV attention plan",
    )
    def test_nvfp4_kv_of_16_sequences(self) -> None:
        # the global layer on the plan's NVFP4 mode; the sliding layers keep BF16
        # storage
        self.assertEqual(
            self._export(16, "nvfp4"),
            {"global_nvfp4_fused": 1, "sliding": 3},
        )


if __name__ == "__main__":
    unittest.main()
