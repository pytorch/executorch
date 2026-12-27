# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 MLP adaptation keeps weights and the CPU/decode path intact."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# The CUDA NVFP4 transformation needs Triton; CPU-only and macOS jobs skip.
pytest.importorskip("triton")

from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor  # noqa: E402
from executorch.examples.models.muse_glimmer.model.model import (  # noqa: E402
    MuseGlimmerMLP,
)
from executorch.examples.models.muse_glimmer.source_transformations.nvfp4 import (  # noqa: E402
    CudaNVFP4MLP,
    install_nvfp4_gate_up_epilogues,
)


def nvfp4_weight(rows, dtype=torch.bfloat16):
    q = torch.randint(0, 256, (rows, 96), dtype=torch.uint8)
    s = torch.full((rows, 12), 0.0625).to(torch.float8_e4m3fn).view(torch.uint8)
    weight = CudaNVFP4Tensor(q, s, torch.tensor([0.25]), orig_dtype=dtype)
    return torch.nn.Parameter(weight, requires_grad=False)


def make_mlp(nvfp4, dtype=torch.bfloat16):
    config = SimpleNamespace(
        dim=192,
        ffn_dim=35,
        norm_eps=1e-6,
        fuse_gate_up=True,
        swiglu_fp32=False,
        fp32_norm_gains=False,
    )
    module = MuseGlimmerMLP(config).to(dtype).eval()
    if nvfp4:
        module.gate_up_proj.weight = nvfp4_weight(70, dtype)
    return module


def test_adapter_preserves_parameters_and_cpu_fallback():
    original = make_mlp(True)
    other = make_mlp(False)
    model = SimpleNamespace(
        layers=[SimpleNamespace(mlp=original), SimpleNamespace(mlp=other)]
    )
    inputs = [torch.randn(1, m, 192, dtype=torch.bfloat16) for m in (1, 5)]
    before = [original(x) for x in inputs]
    state_keys = set(original.state_dict())
    assert install_nvfp4_gate_up_epilogues(model) == 1
    adapted = model.layers[0].mlp
    assert isinstance(adapted, CudaNVFP4MLP) and not adapted.training
    assert model.layers[1].mlp is other
    assert adapted.norm is original.norm and adapted.down_proj is original.down_proj
    assert adapted.gate_up_proj.weight is original.gate_up_proj.weight
    assert set(adapted.state_dict()) == state_keys
    # The adapter's SiLU-gating rounds once, where the unadapted module rounds
    # gate and up to BF16 first: equal up to those roundings.
    for x, expected in zip(inputs, before):
        torch.testing.assert_close(adapted(x), expected, rtol=2e-2, atol=2e-2)


def test_fp16_mlp_takes_the_epilogue():
    original = make_mlp(True, torch.float16)
    model = SimpleNamespace(layers=[SimpleNamespace(mlp=original)])
    x = torch.randn(1, 5, 192, dtype=torch.float16)
    expected = original(x)
    assert install_nvfp4_gate_up_epilogues(model) == 1
    actual = model.layers[0].mlp(x)
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_unfused_nvfp4_gate_up_raises():
    """Separate NVFP4 gate and up projections would round each before the
    SiLU-gating: installing the epilogues refuses them."""
    config = SimpleNamespace(
        dim=192,
        ffn_dim=35,
        norm_eps=1e-6,
        fuse_gate_up=False,
        swiglu_fp32=False,
        fp32_norm_gains=False,
    )
    mlp = MuseGlimmerMLP(config).bfloat16().eval()
    mlp.gate_proj.weight = nvfp4_weight(35)
    mlp.up_proj.weight = nvfp4_weight(35)
    model = SimpleNamespace(
        layers=[SimpleNamespace(mlp=make_mlp(True)), SimpleNamespace(mlp=mlp)]
    )
    with pytest.raises(ValueError, match="layer 1: NVFP4 gate and up"):
        install_nvfp4_gate_up_epilogues(model)
    # Unfused BF16 projections stay as they are.
    plain = MuseGlimmerMLP(config).bfloat16().eval()
    model = SimpleNamespace(layers=[SimpleNamespace(mlp=plain)])
    assert install_nvfp4_gate_up_epilogues(model) == 0


def test_adapter_reads_the_policy_at_trace_time(monkeypatch):
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp16")
    module = CudaNVFP4MLP(make_mlp(True))
    with pytest.raises(ValueError, match="ET_CUDA_NVFP4_PREFILL_OUTPUT"):
        module(torch.randn(1, 5, 192, dtype=torch.bfloat16))


def test_gate_up_export_preserves_parameter_fqns(monkeypatch):
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
    from executorch.backends.cuda.triton.kernels import nvfp4_gated_gemm

    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: True)
    monkeypatch.setattr(nvfp4_gated_gemm, "_has_native_fp4_conversion", lambda: True)
    module = CudaNVFP4MLP(make_mlp(True)).eval()
    exported = torch.export.export(
        module,
        (torch.randn(1, 17, 192, dtype=torch.bfloat16),),
        dynamic_shapes=({1: torch.export.Dim("tokens", min=5, max=64)},),
        strict=True,
    ).run_decompositions()
    inputs = exported.graph_signature.input_specs
    targets = {item.target for item in inputs if item.kind.name == "PARAMETER"}
    assert {
        "gate_up_proj.parametrizations.weight.original0",
        "gate_up_proj.parametrizations.weight.original1",
        "gate_up_proj.parametrizations.weight.original2",
    } <= targets
    assert not any(item.kind.name == "CONSTANT_TENSOR" for item in inputs)
    assert any(
        "nvfp4_nvfp4_gate_up" in str(node.target) for node in exported.graph.nodes
    )


def test_marked_projections_export_with_their_activation_dtypes():
    from executorch.examples.models.muse_glimmer.export.export_solo import (
        apply_nvfp4_attn_act,
    )

    def linear():
        q = torch.randint(0, 256, (64, 96), dtype=torch.uint8)
        s = torch.full((64, 12), 0.0625).to(torch.float8_e4m3fn).view(torch.uint8)
        weight = CudaNVFP4Tensor(q, s, torch.tensor([0.25]))
        lin = torch.nn.Linear(192, 64, bias=False)
        lin.weight = torch.nn.Parameter(weight, requires_grad=False)
        return lin

    layer = torch.nn.Module()
    layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
    layer.self_attn.o_proj, layer.mlp.down_proj = linear(), linear()
    model = SimpleNamespace(layers=[layer], lm_head=linear())
    # The CUDA default: BF16 attention projections and LM head, NVFP4 FFN.
    apply_nvfp4_attn_act(model, "cuda", None)
    for projection, act in (
        (layer.self_attn.o_proj, "bf16"),
        (model.lm_head, "bf16"),
        (layer.mlp.down_proj, "nvfp4"),
    ):
        for rows in (1, 8, 200):
            x = torch.randn(rows, 192, dtype=torch.bfloat16)
            exported = torch.export.export(projection.eval(), (x,))
            targets = [
                str(node.target)
                for node in exported.run_decompositions().graph.nodes
                if node.op == "call_function"
            ]
            ops = [t for t in targets if t.startswith("triton.")]
            quantized = [t for t in ops if "nvfp4_nvfp4_" in t or "act_qdq" in t]
            assert not any("mxfp8" in t or "dequantize_nvfp4" in t for t in targets)
            if act == "bf16":
                assert ops and not quantized
            else:
                assert quantized and not any("nvfp4_bf16_" in t for t in ops)


def test_portable_nvfp4_checkpoint_takes_the_cuda_act_policy():
    """A state dict of portable NVFP4 weights under the decoder's unfused
    names (as a post-training quantizer writes it), with static activation
    scales on the FFN only, through the CUDA loader tail and the export's
    activation policy: the fused FFN keeps its static scales and the global
    scale; attention and LM head run BF16 activations."""
    from dataclasses import replace

    from executorch.examples.models.muse_glimmer.export.export_solo import (
        apply_nvfp4_attn_act,
    )
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        _finalize,
    )
    from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
    from executorch.examples.models.muse_glimmer.tests.test_pipeline import GGUF_CONFIG
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

    config = replace(GGUF_CONFIG, n_layers=2, fuse_qkv=False, fuse_gate_up=False)
    generator = torch.Generator().manual_seed(0)
    fc1, fc2 = 2.0**-7, 2.0**-6

    def nvfp4(shape, gs, act=None):
        n, k = shape
        q = torch.randint(0, 2**31, (n, k // 8), dtype=torch.int64, generator=generator)
        s = torch.randint(
            0x30, 0x40, (n, k // 16), dtype=torch.uint8, generator=generator
        )
        pts = torch.reciprocal(torch.tensor(gs))
        return ExportableNVFP4Tensor(
            q.to(torch.uint32), s, pts, 16, torch.bfloat16, act, global_scale=gs
        )

    sd = {}
    for name, p in MuseGlimmerModel(config).named_parameters():
        if p.dim() != 2:
            sd[name] = p.detach().bfloat16()
        elif ".self_attn." in name:
            sd[name] = nvfp4(p.shape, 2688.0)
        elif ".mlp.down_proj." in name:
            sd[name] = nvfp4(p.shape, 1344.0, fc2)
        elif ".mlp." in name:
            sd[name] = nvfp4(p.shape, 672.0, fc1)
        else:
            sd[name] = nvfp4(p.shape, 336.0)
    model = _finalize(sd, "cuda", config, torch.bfloat16)
    apply_nvfp4_attn_act(model, "cuda", None)
    assert config.fuse_qko and config.fuse_gate_up
    for layer in model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        for linear in (attn.qko_proj, attn.v_proj, attn.o_proj):
            assert isinstance(linear.weight, CudaNVFP4Tensor)
            assert linear.weight.act_dtype == "bf16"
            assert linear.weight.global_scale.tolist() == [[2688.0]]
        for linear, gs, act in (
            (mlp.gate_up_proj, 672.0, fc1),
            (mlp.down_proj, 1344.0, fc2),
        ):
            assert linear.weight.act_dtype == "nvfp4"
            assert linear.weight.act_per_tensor_scale.tolist() == [[act]]
            assert linear.weight.global_scale.tolist() == [[gs]]
    assert model.lm_head.weight.act_dtype == "bf16"
    assert model.lm_head.weight.global_scale.tolist() == [[336.0]]
    assert model.embed_tokens.weight.global_scale.tolist() == [[336.0]]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
def test_adapter_serialized_dynamic_m():
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from executorch.runtime import Runtime

    torch.manual_seed(42)
    module = CudaNVFP4MLP(make_mlp(True)).eval()
    torch.manual_seed(42)
    reference = CudaNVFP4MLP(make_mlp(True)).eval().cuda()
    x = torch.randn(1, 17, 192, dtype=torch.bfloat16)
    exported = torch.export.export(
        module,
        (x,),
        dynamic_shapes=({1: torch.export.Dim("tokens", min=1, max=64)},),
        strict=True,
    )
    lowered = to_edge_transform_and_lower(
        exported,
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    from executorch.backends.cuda.cuda_weight_collector import decode_cuda_aoti_metadata
    from executorch.exir._serialize._program import deserialize_pte_binary

    program = deserialize_pte_binary(bytes(lowered.buffer))
    metadata = decode_cuda_aoti_metadata(
        program.program.backend_delegate_data[
            program.program.execution_plan[0].delegates[0].processed.index
        ].data
    )
    assert not any(
        entry.fqn.startswith("_tensor_constant") for entry in metadata.entries
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "mlp.pte"
        with path.open("wb") as output:
            lowered.write_to_file(output)
        lowered.write_tensor_data_to_file(folder)
        data = next(Path(folder).glob("*.ptd"))
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # The in-process runtime in fbcode has no CUDA backend.
            return
        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(data))
            .load_method("forward")
        )
        for m in (1, 5, 17, 37, 64):
            value = torch.randn(1, m, 192, dtype=x.dtype)
            expected = reference(value.cuda()).cpu()
            actual = method.execute([value])[0].cpu()
            torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.04)


def test_cuda_source_transformations_swap_every_nvfp4_mlp():
    """A portable NVFP4 state dict under the decoder's unfused names, with
    different gate and up global scales, loads through the CUDA loader tail
    into fused per-row-scale weights, and the CUDA transforms swap every MLP."""
    from dataclasses import replace

    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        _finalize,
    )
    from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
    from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
        cuda_source_transformations,
    )
    from executorch.examples.models.muse_glimmer.tests.test_pipeline import GGUF_CONFIG
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

    config = replace(GGUF_CONFIG, fuse_qkv=False, fuse_gate_up=False)
    generator = torch.Generator().manual_seed(0)

    def nvfp4(shape, pts):
        n, k = shape
        q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=generator)
        s = torch.randint(
            0x30, 0x40, (n, k // 16), dtype=torch.uint8, generator=generator
        )
        return ExportableNVFP4Tensor(
            q.view(torch.uint32), s, torch.tensor(pts), 16, torch.bfloat16
        )

    shards = {}
    for name, p in MuseGlimmerModel(config).named_parameters():
        if p.dim() != 2:
            shards[name] = p.detach().bfloat16()
        elif name.endswith("mlp.gate_proj.weight"):
            shards[name] = nvfp4(p.shape, 0.5)
        else:
            shards[name] = nvfp4(p.shape, 0.25)
    model = _finalize(dict(shards), "cuda", config, torch.bfloat16)
    assert config.fuse_gate_up
    nvfp4 = [p for p in model.parameters() if isinstance(p, CudaNVFP4Tensor)]
    assert nvfp4 and {p.act_dtype for p in nvfp4} == {"nvfp4"}
    cuda_source_transformations(model)
    for i, layer in enumerate(model.layers):
        assert isinstance(layer.mlp, CudaNVFP4MLP)
        fused = layer.mlp.gate_up_proj.weight
        assert fused.per_tensor_scale.numel() == fused.shape[0]
        expected = torch.cat(
            [
                shards[f"layers.{i}.mlp.{p}_proj.weight"].dequantize()
                for p in ("gate", "up")
            ]
        )
        assert torch.equal(fused.dequantize(), expected)
