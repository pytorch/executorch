# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Exercise packed tensors through export, CUDA AOTI and a serialized PTE."""

import contextlib
import sys
import tempfile
from pathlib import Path

import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.autotune.launch_params import clear_launch_param_cache
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.nvfp4_tensor import (
    CudaNVFP4Tensor,
    nvfp4_folded_activation_reference,
)
from executorch.backends.cuda.tests.nvfp4_gemma_test_utils import GemmaPacked
from executorch.backends.cuda.tests.nvfp4_test_utils import (
    nvfp4_activation_oracle,
    PackedLinear,
)
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _has_native_fp4_conversion,
    nvfp4_quantize_activation,
)
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


def clear_autotuner_caches():
    """Forget the configs the CUDA Triton kernels' ``triton.autotune`` picked
    earlier in this process: the tile kernels key their cache on the shape and
    dtypes, so a case that launches a kernel an earlier case already tuned
    (e.g. the BF16-activation tile that emulated NVFP4 routes reuse) would
    time no candidates."""
    from triton.runtime.autotuner import Autotuner

    prefix = "executorch.backends.cuda.triton.kernels."
    for name, module in list(sys.modules.items()):
        if name.startswith(prefix):
            for value in list(vars(module).values()):
                if isinstance(value, Autotuner):
                    value.cache.clear()


@pytest.fixture(autouse=True)
def cold_pick_cache(monkeypatch):
    clear_launch_param_cache()
    clear_autotuner_caches()
    for name in (
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "act,m,dynamic,fp32",
    [
        ("bf16", 1, False, False),
        # Hints no other case tunes, so their tiles are timed here.
        ("bf16", 37, True, False),
        ("bf16", 45, True, True),
        ("nvfp4", 1, False, False),
        ("nvfp4", 16, False, False),
        ("nvfp4", 24, True, False),
        ("nvfp4", 45, True, True),
        # Small-M bucket ops.
        ("bf16", 8, False, False),
        ("nvfp4", 4, False, False),
        ("nvfp4", 8, False, False),
    ],
)
def test_packed_linear_pte(act, m, dynamic, fp32, monkeypatch):
    # The FP32 prefill policy is read at export and baked into the program.
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32" if fp32 else "input")
    import executorch.backends.cuda.cuda_backend as cuda_backend
    from executorch.backends.cuda.triton.kernels import quantized_gemm_utils

    original_context = cuda_backend.autotune_launch_params
    observed_picks = []
    config_graph_timings = []
    original_config_timing = quantized_gemm_utils.time_with_cuda_graph_us_counted

    def capture_config_timing(kernel_call, **kwargs):
        result = original_config_timing(kernel_call, **kwargs)
        if quantized_gemm_utils.graph_timing_active():
            config_graph_timings.append(result)
        return result

    monkeypatch.setattr(
        quantized_gemm_utils,
        "time_with_cuda_graph_us_counted",
        capture_config_timing,
    )

    @contextlib.contextmanager
    def capture_tuning(*args, **kwargs):
        with original_context(*args, **kwargs) as stats:
            yield stats
        observed_picks.extend(stats.picks)

    monkeypatch.setattr(cuda_backend, "autotune_launch_params", capture_tuning)
    module = PackedLinear().eval()
    module.weight = module.weight.with_act_dtype(act)
    x = torch.randn(m, 192, dtype=torch.bfloat16)
    shapes = ({0: torch.export.Dim("tokens", min=1, max=64)},) if dynamic else None
    ep = torch.export.export(module, (x,), dynamic_shapes=shapes, strict=True)
    lowered = to_edge_transform_and_lower(
        ep,
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    assert config_graph_timings, (
        "NVFP4 tile candidates must use CUDA graph timing during AOTI, "
        "as split-K candidates do"
    )
    assert observed_picks

    decode = any("nvfp4_nvfp4_decode" in str(n.target) for n in ep.graph.nodes)

    def reference(value):
        dtype = torch.float32 if fp32 else value.dtype
        if act == "bf16":
            weight = module.weight.dequantize(dtype)
            return F.linear(value.to(dtype), weight, module.bias.to(dtype))
        oracle = nvfp4_activation_oracle(value, module.weight, decode=decode)
        return oracle.to(dtype) + module.bias.to(dtype)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nvfp4.pte"
        with path.open("wb") as f:
            lowered.write_to_file(f)
        lowered.write_tensor_data_to_file(tmp)
        data = next(Path(tmp).glob("*.ptd"))
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # The in-process runtime in fbcode has no CUDA backend.
            return
        from executorch.runtime import Runtime

        runtime = Runtime.get().load_program(str(path), data_path=str(data))
        method = runtime.load_method("forward")
        actual = method.execute([x])[0].clone()
        if dynamic:
            # Exercise grouped M tiling and the split-K workspace at sizes
            # different from the shape used by compilation/autotuning.
            for rows in [1, 5, 37, 64]:
                value = torch.randn(rows, 192, dtype=x.dtype)
                result = method.execute([value])[0].cpu()
                torch.testing.assert_close(
                    result, reference(value), rtol=0.03, atol=0.03
                )
    torch.testing.assert_close(actual.cpu(), reference(x), rtol=0.03, atol=0.03)


@pytest.mark.parametrize("act", ["bf16", "nvfp4"])
def test_dequant_prefill_pte(act, monkeypatch):
    """Dynamic M past the M <= 64 bucket: dequant + matmul prefill (the
    non-native dispatch, on any GPU), which auto and dequant both trace; NVFP4
    weights quantize-dequantize the activations first. The program is lowered
    and run once."""
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch

    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: False)
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "input")
    module = PackedLinear().eval()
    module.weight = module.weight.with_act_dtype(act)
    x = torch.randn(100, 192, dtype=torch.bfloat16)
    for impl in ("auto", "dequant"):
        monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", impl)
        ep = torch.export.export(
            module,
            (x,),
            dynamic_shapes=({0: torch.export.Dim("tokens", min=1, max=256)},),
            strict=True,
        )
        targets = {str(node.target) for node in ep.graph.nodes}
        assert "triton.nvfp4_dequant.default" in targets, impl
        assert ("triton.nvfp4_act_qdq.default" in targets) == (act == "nvfp4")
    lowered = to_edge_transform_and_lower(
        ep,
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    from executorch.export.utils import is_fbcode

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nvfp4.pte"
        with path.open("wb") as f:
            lowered.write_to_file(f)
        lowered.write_tensor_data_to_file(tmp)
        data = next(Path(tmp).glob("*.ptd"))
        if is_fbcode():
            # The in-process runtime in fbcode has no CUDA backend.
            return
        from executorch.runtime import Runtime

        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(data))
            .load_method("forward")
        )
        for rows in [1, 5, 64, 65, 100, 256]:
            value = torch.randn(rows, 192, dtype=x.dtype)
            if act == "bf16":
                expected = F.linear(value, module.weight.dequantize(), module.bias)
            else:
                # The dequant route folds the row global scale into the
                # BF16 activations.
                a = nvfp4_folded_activation_reference(value).float()
                w = module.weight.dequantize(torch.bfloat16).float()
                expected = (a @ w.T).bfloat16() + module.bias
            actual = method.execute([value])[0].cpu()
            torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)


@pytest.mark.parametrize("act", ["bf16", "nvfp4"])
def test_gemma_packed_modules_pte(act, monkeypatch):
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "input")
    module = GemmaPacked(act_dtype=act).eval()
    ids = torch.tensor([[1, 5], [69, 0]])
    x = torch.randn(37, 192, dtype=torch.bfloat16)
    lowered = to_edge_transform_and_lower(
        torch.export.export(module, (ids, x), strict=True),
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    weight = module.linear.weight
    if act == "bf16":
        expected = F.linear(x, weight.dequantize())
    elif not _has_native_fp4_conversion():
        # The emulated routes these 37 rows take consume a fake-quantized
        # reference's activations: the row global scale folded into BF16.
        a = nvfp4_folded_activation_reference(x, weight.act_per_tensor_scale)
        w = weight.dequantize(torch.bfloat16).float()
        expected = (a.float() @ w.T).bfloat16()
    else:
        q, s, g = nvfp4_quantize_activation(
            x.cuda(), weight.act_per_tensor_scale.cuda()
        )
        a = CudaNVFP4Tensor(q.cpu(), s.cpu(), torch.ones(1), orig_dtype=torch.float32)
        expected = (
            (a.dequantize() * g.cpu()[:, None]) @ weight.dequantize(torch.float32).T
        ).bfloat16()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gemma_packed.pte"
        with path.open("wb") as f:
            lowered.write_to_file(f)
        lowered.write_tensor_data_to_file(tmp)
        data = next(Path(tmp).glob("*.ptd"))
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            return
        from executorch.runtime import Runtime

        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(data))
            .load_method("forward")
        )
        rows, out = (t.cpu() for t in method.execute([ids, x]))
    assert torch.equal(rows, module.embedding.weight.dequantize()[ids])
    torch.testing.assert_close(out, expected, rtol=0.03, atol=0.03)
