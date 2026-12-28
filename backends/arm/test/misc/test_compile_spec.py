# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from enum import Enum

import torch

from executorch.backends.arm.common.pipeline_config import (
    ArmPassPipelineConfig,
    LeakyReLULoweringConfig,
    SoftmaxDecompositionConfig,
)
from executorch.backends.arm.ethosu import (
    EthosUCompileSpec,
    VelaExternalBlockPlacements,
)
from executorch.backends.arm.tosa.backend import TOSABackend
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.partitioner import TOSAPartitioner
from executorch.backends.arm.vgf import (
    backend as vgf_backend,
    partitioner as vgf_partitioner,
    VgfBackend,
    VgfCompileSpec,
    VgfPartitioner,
)
from executorch.exir._warnings import ExperimentalWarning
from executorch.exir.backend.backend_api import to_backend
from executorch.exir.backend.backend_details import PreprocessResult
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.backend.partitioner import PartitionResult
from pytest import fixture, mark, raises, warns


def test_vgf_selective_aliasing_preserves_other_mutable_state(monkeypatch):
    class MixedState(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.zeros(4, dtype=torch.int8))
            self.register_buffer("recurrent", torch.zeros(4))

        def forward(self, x, y):
            self.cache.add_(x)
            self.recurrent.add_(y)
            return self.cache.to(torch.float32) + self.recurrent

    partitioner = VgfPartitioner(
        VgfCompileSpec(alias_buffer_mutations=True), mutable_buffer_names={"cache"}
    )

    def tag_every_op(_self, program):
        for node in program.graph.nodes:
            if node.op == "call_function":
                node.meta["delegation_tag"] = "tag0"
        return PartitionResult(program, {"tag0": partitioner.delegation_spec})

    monkeypatch.setattr(TOSAPartitioner, "partition", tag_every_op)
    monkeypatch.setattr(
        TOSABackend,
        "_preprocess",
        staticmethod(lambda *args: PreprocessResult(processed_bytes=b"tosa")),
    )
    monkeypatch.setattr(
        VgfBackend, "_compile_tosa_flatbuffer", staticmethod(lambda *args: b"vgf")
    )
    monkeypatch.setattr(vgf_backend, "arm_get_first_delegation_tag", lambda _: "tag0")
    program = torch.export.export(
        MixedState(), (torch.ones(4, dtype=torch.int8), torch.ones(4))
    ).run_decompositions()
    lowered = to_backend(program, partitioner)
    assert set(lowered.graph_signature.buffers_to_mutate.values()) == {"recurrent"}
    delegates = [
        m for m in lowered.graph_module.modules() if hasattr(m, "compile_specs")
    ]
    assert len(delegates) == 1
    specs = {s.key: s.value for s in delegates[0].compile_specs}
    assert specs["mutable_buffer_pairs"]
    assert not any(key.startswith("vgf_shared_") for key in specs)


@mark.parametrize("dtype", [torch.int16, torch.float16, torch.int32])
def test_vgf_mutable_aliasing_rejects_unsupported_dtype(dtype):
    class State(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.zeros(4, dtype=dtype))

        def forward(self, value):
            self.state.add_(value)
            return self.state * 2

    program = torch.export.export(
        State(), (torch.ones(4, dtype=dtype),)
    ).run_decompositions()
    partitioner = VgfPartitioner(VgfCompileSpec(alias_buffer_mutations=True))
    with raises(ValueError, match="must use torch.int8 or torch.float32"):
        partitioner._validate_mutable_buffers(program)


def test_compile_spec_u55_INT():
    compile_spec = (
        EthosUCompileSpec(
            "ethos-u55",
            extra_flags=["--my-flag"],
            external_block_placements=VelaExternalBlockPlacements(
                cmd_data="mem1",
                weight_data="mem2",
            ),
        )
        .dump_intermediate_artifacts_to("my_path")
        .dump_debug_info(EthosUCompileSpec.DebugMode.TOSA)
    )
    spec_list = compile_spec._to_list()

    roundtripped = EthosUCompileSpec._from_list(spec_list)
    assert roundtripped == compile_spec
    assert roundtripped.external_block_placements == VelaExternalBlockPlacements(
        cmd_data="mem1",
        weight_data="mem2",
    )
    assert "--my-flag" in compile_spec.compiler_flags
    assert "--output-format=raw" in compile_spec.compiler_flags
    with raises(ValueError, match="Incorrect output format"):
        VgfCompileSpec._from_list(spec_list)

    spec_list.pop(0)
    with raises(ValueError, match="No tosa_spec in compile spec."):
        EthosUCompileSpec._from_list(spec_list)


def test_ethos_u55_defaults_to_stable_softmax_u55_INT():
    """Test that EthosUCompileSpec for U55 defaults to STABLE softmax config."""
    compile_spec = EthosUCompileSpec("ethos-u55-128")
    pipeline_config = compile_spec._get_pass_pipeline_config()
    assert pipeline_config.softmax == SoftmaxDecompositionConfig.STABLE


def test_ethos_u65_defaults_to_high_end_dedicated_sram_u65_INT():
    compile_spec = EthosUCompileSpec("ethos-u65-256")

    assert "--accelerator-config=ethos-u65-256" in compile_spec.compiler_flags
    assert "--system-config=Ethos_U65_High_End" in compile_spec.compiler_flags
    assert "--memory-mode=Dedicated_Sram_384KB" in compile_spec.compiler_flags
    assert compile_spec.tosa_spec.is_U55_subset


def test_ethos_u85_defaults_to_masked_softmax_u85_INT():
    """Test that EthosUCompileSpec for U85 defaults to MASKED softmax config."""
    compile_spec = EthosUCompileSpec("ethos-u85-256")
    pipeline_config = compile_spec._get_pass_pipeline_config()
    roundtripped = EthosUCompileSpec._from_list(compile_spec._to_list())
    assert pipeline_config.softmax == SoftmaxDecompositionConfig.MASKED
    assert roundtripped.external_block_placements == VelaExternalBlockPlacements()


def test_compile_spec_vgf_no_quant():
    compile_spec = (
        VgfCompileSpec(compiler_flags=["--my-flag"])
        .dump_intermediate_artifacts_to("my_path")
        .dump_debug_info(None)
    )
    compile_spec2 = VgfCompileSpec(
        compiler_flags=["--my-flag2"]
    ).dump_intermediate_artifacts_to("my_path")

    spec_list = compile_spec._to_list()

    assert VgfCompileSpec._from_list(spec_list) == compile_spec
    assert VgfCompileSpec._from_list(spec_list) != compile_spec2
    with raises(ValueError, match="Incorrect output format"):
        EthosUCompileSpec._from_list(spec_list)


def test_compile_spec_vgf_default_enables_bf16():
    """The default VGF spec advertises BF16 without dropping other
    extensions.
    """
    spec = VgfCompileSpec()
    assert spec.tosa_spec.support_float()
    assert spec.tosa_spec.support_integer()
    assert spec.tosa_spec.support_extension("int4")
    assert spec.tosa_spec.support_extension("int16")
    assert spec.tosa_spec.support_extension("bf16")

    roundtripped = VgfCompileSpec._from_list(spec._to_list())
    assert roundtripped.tosa_spec.support_extension("bf16")


def test_compile_spec_vgf_explicit_tosa_spec_does_not_enable_bf16():
    """Opting into a narrower TOSA spec must still remain possible."""
    spec = VgfCompileSpec("TOSA-1.0+FP+INT+int4+int16")
    assert not spec.tosa_spec.support_extension("bf16")


def test_compile_spec_vgf_defaults_leaky_relu_to_decompose():
    compile_spec = VgfCompileSpec()
    pipeline_config = compile_spec._get_pass_pipeline_config()

    assert pipeline_config.leaky_relu is LeakyReLULoweringConfig.DECOMPOSE


def test_alias_buffer_mutations_roundtrip_vgf_FP_INT():
    compile_spec = VgfCompileSpec(alias_buffer_mutations=True)
    serialized = compile_spec._to_list()
    serialized.append(CompileSpec("mutable_buffer_pairs", b"0:0:0"))
    roundtripped = VgfCompileSpec._from_list(serialized)

    assert roundtripped == compile_spec
    assert roundtripped.alias_buffer_mutations is True


def test_alias_buffer_mutations_with_debug_info_roundtrip_vgf_FP_INT():
    compile_spec = VgfCompileSpec(emit_debug_info=True, alias_buffer_mutations=True)
    roundtripped = VgfCompileSpec._from_list(compile_spec._to_list())

    assert roundtripped == compile_spec
    assert roundtripped.emit_debug_info is True
    assert roundtripped.alias_buffer_mutations is True


def test_alias_buffer_mutations_defaults_off_vgf_FP_INT():
    assert VgfCompileSpec().alias_buffer_mutations is False
    assert VgfCompileSpec() != VgfCompileSpec(alias_buffer_mutations=True)


def test_vgf_compile_spec_equality_covers_serialized_settings():
    baseline = VgfCompileSpec()
    assert baseline != VgfCompileSpec(emit_debug_info=True)
    assert baseline != VgfCompileSpec(compiler_flags=["--different-flag"])
    assert baseline != VgfCompileSpec(tosa_spec="TOSA-1.0+INT")

    different_pipeline = VgfCompileSpec()
    different_pipeline.set_pass_pipeline_config(
        ArmPassPipelineConfig(softmax=SoftmaxDecompositionConfig.STABLE)
    )
    assert baseline != different_pipeline
    assert (
        VgfCompileSpec._from_list(different_pipeline._to_list()) == different_pipeline
    )


def test_alias_buffer_mutation_compile_specs_are_partition_local(monkeypatch):
    partitioner = VgfPartitioner(VgfCompileSpec(alias_buffer_mutations=True))
    shared_spec = partitioner.delegation_spec
    tagged_program = object()
    partition_result = PartitionResult(
        tagged_program,
        {
            "tag0": shared_spec,
            "tag1": shared_spec,
        },
    )

    def fake_partition(_self, _exported_program):
        return partition_result

    monkeypatch.setattr(TOSAPartitioner, "partition", fake_partition)
    monkeypatch.setattr(partitioner, "_validate_mutable_buffers", lambda _: None)
    monkeypatch.setattr(vgf_partitioner, "tag_mutated_buffer", lambda _: None)
    monkeypatch.setattr(partitioner, "_check_mutable_buffers_owned", lambda _: None)

    result = partitioner.partition(tagged_program)
    tag0_specs = result.partition_tags["tag0"].compile_specs
    tag1_specs = result.partition_tags["tag1"].compile_specs

    assert tag0_specs is not tag1_specs
    assert tag0_specs is not shared_spec.compile_specs
    assert tag1_specs is not shared_spec.compile_specs
    assert CompileSpec(vgf_backend.MUTABLE_BUFFER_OWNERSHIP_KEY, b"1") in tag0_specs
    assert CompileSpec(vgf_backend.MUTABLE_BUFFER_OWNERSHIP_KEY, b"1") in tag1_specs
    assert all(
        spec.key != vgf_backend.MUTABLE_BUFFER_OWNERSHIP_KEY
        for spec in shared_spec.compile_specs
    )

    tag0_specs.append(CompileSpec("mutable_buffer_pairs", b"0:0:0"))
    assert all(spec.key != "mutable_buffer_pairs" for spec in tag1_specs)
    assert all(spec.key != "mutable_buffer_pairs" for spec in shared_spec.compile_specs)


@mark.parametrize("returned", [False, True])
def test_vgf_aliasing_rejects_a_buffer_the_delegate_cannot_own(monkeypatch, returned):
    class MutatingCache(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.zeros(4, dtype=torch.int8))

        def forward(self, x):
            self.cache.add_(x)
            # A delegate cannot own a buffer whose new value is returned.
            return self.cache if returned else self.cache + 1

    partitioner = VgfPartitioner(VgfCompileSpec(alias_buffer_mutations=True))

    def tag_every_op(_self, program):
        for node in program.graph.nodes:
            if node.op == "call_function":
                node.meta["delegation_tag"] = "tag0"
        return PartitionResult(program, {"tag0": partitioner.delegation_spec})

    monkeypatch.setattr(TOSAPartitioner, "partition", tag_every_op)
    exported_program = torch.export.export(
        MutatingCache(), (torch.ones(4, dtype=torch.int8),)
    ).run_decompositions()
    if returned:
        with raises(ValueError, match="cannot be aliased"):
            partitioner.partition(exported_program)
    else:
        partitioner.partition(exported_program)


def test_vgf_direct_aliasing_requires_partitioner(monkeypatch):

    class MutatingCache(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.zeros(4, dtype=torch.int8))

        def forward(self, x):
            self.cache.add_(x)
            return self.cache

    monkeypatch.setattr(
        TOSABackend,
        "_preprocess",
        staticmethod(lambda *args: PreprocessResult(processed_bytes=b"tosa")),
    )
    monkeypatch.setattr(
        VgfBackend,
        "_compile_tosa_flatbuffer",
        staticmethod(lambda *args: b"vgf"),
    )
    monkeypatch.setattr(
        vgf_backend, "arm_get_first_delegation_tag", lambda graph_module: "test"
    )

    exported_program = torch.export.export(
        MutatingCache(), (torch.ones(4, dtype=torch.int8),)
    ).run_decompositions()
    original_specs = VgfCompileSpec(alias_buffer_mutations=True)._to_list()
    with raises(ValueError, match="requires VgfPartitioner"):
        to_backend("VgfBackend", exported_program, original_specs)

    partitioned_specs = original_specs + [
        CompileSpec(vgf_backend.MUTABLE_BUFFER_OWNERSHIP_KEY, b"1")
    ]
    first = to_backend("VgfBackend", exported_program, partitioned_specs)

    def pairs(specs):
        return [spec for spec in specs if spec.key == "mutable_buffer_pairs"]

    assert not pairs(original_specs)
    assert len(pairs(first.compile_specs)) == 1
    assert all(
        spec.key != vgf_backend.MUTABLE_BUFFER_OWNERSHIP_KEY
        for spec in first.compile_specs
    )
    with raises(ValueError, match="requires VgfPartitioner"):
        to_backend("VgfBackend", first.original_module, first.compile_specs)

    disabled_specs = VgfCompileSpec()._to_list() + pairs(first.compile_specs)
    without_aliasing = to_backend("VgfBackend", exported_program, disabled_specs)
    assert not pairs(without_aliasing.compile_specs)
    assert len(pairs(disabled_specs)) == 1


def test_compile_spec_tosa_defaults_leaky_relu_to_decompose():
    compile_spec = TosaCompileSpec("TOSA-1.0+INT")
    pipeline_config = compile_spec._get_pass_pipeline_config()

    assert pipeline_config.leaky_relu is LeakyReLULoweringConfig.DECOMPOSE


def test_compile_spec_tosa_INT():
    compile_spec = TosaCompileSpec("TOSA-1.0+INT")
    spec_list = compile_spec._to_list()

    assert TosaCompileSpec._from_list(spec_list) == compile_spec
    with raises(ValueError, match="Incorrect output format"):
        VgfCompileSpec._from_list(spec_list)


def test_preserve_io_quantization_roundtrip_vgf_FP_INT():
    compile_spec = VgfCompileSpec()._set_preserve_io_quantization(True)
    roundtripped = VgfCompileSpec._from_list(compile_spec._to_list())
    assert roundtripped.preserve_io_quantization is True


def test_preserve_tosa_dev_mode_roundtrip_vgf_FP_INT():
    compile_spec = VgfCompileSpec()
    roundtripped = VgfCompileSpec._from_list(compile_spec._to_list())
    assert roundtripped.tosa_dev_mode is True


def test_emit_debug_info_roundtrip_vgf_FP_INT():
    disabled = VgfCompileSpec()
    disabled_roundtripped = VgfCompileSpec._from_list(disabled._to_list())
    assert disabled_roundtripped.emit_debug_info is False

    enabled = VgfCompileSpec(emit_debug_info=True)
    enabled_roundtripped = VgfCompileSpec._from_list(enabled._to_list())
    assert enabled_roundtripped.emit_debug_info is True


def test_preserve_io_quantization_warns_for_u55_INT():
    with warns(
        UserWarning,
        match="preserve_io_quantization=True is redundant for INT-only TOSA",
    ):
        EthosUCompileSpec("ethos-u55-128")._set_preserve_io_quantization(True)


def test_preserve_io_quantization_no_warn_for_vgf_FP_INT():
    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        VgfCompileSpec()._set_preserve_io_quantization(True)
    assert len(recorded_warnings) == 0


@mark.parametrize("max_scratch_size", [None, 2097152, 4194304])
def test_ethosu_scratch_capacity_roundtrip(max_scratch_size):
    compile_spec = EthosUCompileSpec("ethos-u55-128", max_scratch_size=max_scratch_size)
    roundtripped = EthosUCompileSpec._from_list(compile_spec._to_list())
    assert roundtripped.max_scratch_size == max_scratch_size
    assert all("max_scratch_size" not in flag for flag in roundtripped.compiler_flags)


@mark.parametrize("max_scratch_size", [0, -1, 1.5, True, "2097152"])
def test_ethosu_scratch_capacity_rejects_invalid_values(max_scratch_size):
    with raises(ValueError, match="max_scratch_size must be a positive integer"):
        EthosUCompileSpec("ethos-u55-128", max_scratch_size=max_scratch_size)


@mark.parametrize("enabled", [False, True])
def test_ethosu_delegate_mutable_buffers_roundtrip_u85_INT(enabled):
    compile_spec = EthosUCompileSpec("ethos-u85-256")
    with warns(ExperimentalWarning, match="experimental"):
        compile_spec.set_delegate_mutable_buffers(enabled)
    flag = "--separate-persistent-region"
    assert (flag in compile_spec.compiler_flags) == enabled
    roundtripped = EthosUCompileSpec._from_list(compile_spec._to_list())
    assert roundtripped.delegate_mutable_buffers == enabled
    assert roundtripped.compiler_flags.count(flag) == int(enabled)


def test_ethosu_persistent_region_extra_flag_does_not_delegate_buffers_u85_INT():
    compile_spec = EthosUCompileSpec(
        "ethos-u85-256", extra_flags=["--separate-persistent-region"]
    )
    roundtripped = EthosUCompileSpec._from_list(compile_spec._to_list())
    assert not compile_spec.delegate_mutable_buffers
    assert not roundtripped.delegate_mutable_buffers


@mark.parametrize("plan_delegate_scratch", [False, True])
def test_ethosu_planned_scratch_roundtrip(plan_delegate_scratch):
    compile_spec = EthosUCompileSpec(
        "ethos-u55-128", plan_delegate_scratch=plan_delegate_scratch
    )
    serialized = compile_spec._to_list()
    roundtripped = EthosUCompileSpec._from_list(serialized)
    assert roundtripped.plan_delegate_scratch is plan_delegate_scratch
    assert (
        roundtripped.compiler_flags == EthosUCompileSpec("ethos-u55-128").compiler_flags
    )
    if not plan_delegate_scratch:
        assert all(spec.key != "plan_delegate_scratch" for spec in serialized)


@mark.parametrize("plan_delegate_scratch", [None, 0, 1, "True"])
def test_ethosu_planned_scratch_rejects_invalid_values(plan_delegate_scratch):
    with raises(ValueError, match="plan_delegate_scratch must be a boolean"):
        EthosUCompileSpec("ethos-u55-128", plan_delegate_scratch=plan_delegate_scratch)


@fixture(params=[EthosUCompileSpec, VgfCompileSpec], ids=["ethosu", "vgf"])
def debug_compile_spec(request):
    if request.param is EthosUCompileSpec:
        return EthosUCompileSpec("ethos-u55")
    return VgfCompileSpec()


@mark.parametrize("mode_name", [None, "JSON", "TOSA"])
def test_dump_debug_info_keyword_and_chaining(debug_compile_spec, mode_name):
    spec = debug_compile_spec
    mode = spec.DebugMode[mode_name] if mode_name else None
    assert spec.tosa_debug_mode is None

    spec.dump_debug_info(debug_mode=mode)
    assert spec.tosa_debug_mode == mode


@mark.parametrize("mode_name", [None, "JSON", "TOSA"])
def test_tosa_debug_mode_serialization(debug_compile_spec, mode_name):
    spec = debug_compile_spec.dump_intermediate_artifacts_to("debug")
    mode = spec.DebugMode[mode_name] if mode_name else None
    spec.dump_debug_info(mode)

    serialized = spec._to_list()
    entries = {entry.key: entry.value for entry in serialized}
    assert entries.get("dump_debug_info") == (mode_name.encode() if mode_name else None)
    assert entries.get("debug_modes") == entries.get("dump_debug_info")
    for omitted_key in ("debug_modes", "dump_debug_info", None):
        restored = type(spec)._from_list(
            [entry for entry in serialized if entry.key != omitted_key]
        )
        assert restored.tosa_debug_mode == mode
        assert restored.debug_modes == ({mode} if mode is not None else set())


@mark.parametrize("mode_name", [None, "JSON", "TOSA"])
def test_tosa_debug_mode_filtering(debug_compile_spec, mode_name):
    spec = debug_compile_spec
    mode = spec.DebugMode[mode_name] if mode_name else None
    spec.dump_debug_info(mode)

    filtered = TOSABackend.filter_tosa_compile_specs(spec)
    assert filtered.tosa_debug_mode == mode
    assert filtered.debug_modes == spec.debug_modes


@mark.parametrize("mode_name", [None, "JSON", "TOSA"])
def test_tosa_debug_mode_direct_assignment(debug_compile_spec, mode_name):
    spec = debug_compile_spec.dump_intermediate_artifacts_to("debug")
    mode = spec.DebugMode[mode_name] if mode_name else None
    spec.tosa_debug_mode = mode

    assert type(spec)._from_list(spec._to_list()).tosa_debug_mode == mode


def test_debug_modes_reject_conflicting_formats(debug_compile_spec):
    spec = debug_compile_spec.dump_debug_info(debug_compile_spec.DebugMode.JSON)

    with raises(ValueError, match="either JSON or TOSA"):
        spec.dump_debug_info([spec.DebugMode.JSON, spec.DebugMode.TOSA])
    assert spec.tosa_debug_mode == spec.DebugMode.JSON


@mark.parametrize("invalid_mode", ["JSON", ["JSON"]])
def test_debug_modes_reject_invalid_type(debug_compile_spec, invalid_mode):
    spec = debug_compile_spec.dump_debug_info(debug_compile_spec.DebugMode.JSON)

    with raises(TypeError, match="DebugMode"):
        spec.dump_debug_info(invalid_mode)
    assert spec.tosa_debug_mode == spec.DebugMode.JSON


class _ExtendedDebugCompileSpec(TosaCompileSpec):
    class DebugMode(Enum):
        JSON = 1
        TOSA = 2
        EXTRA = 3
        OTHER = 4


@fixture
def extended_debug_spec():
    return _ExtendedDebugCompileSpec("TOSA-1.0+INT")


@mark.parametrize("mode_name", [None, "JSON", "TOSA"])
def test_debug_modes_roundtrip(extended_debug_spec, mode_name):
    spec = extended_debug_spec.dump_intermediate_artifacts_to("debug")
    modes = spec.DebugMode
    mode = modes[mode_name] if mode_name else None
    selected_modes = [modes.EXTRA, modes.OTHER]
    if mode is not None:
        selected_modes.append(mode)
    spec.dump_debug_info(selected_modes)

    restored = type(spec)._from_list(spec._to_list())
    assert restored.tosa_debug_mode == mode
    assert restored.debug_modes == set(selected_modes)


def test_debug_modes_serialize_sorted_and_unique(extended_debug_spec):
    spec = extended_debug_spec.dump_intermediate_artifacts_to("debug")
    modes = spec.DebugMode
    spec.dump_debug_info([modes.OTHER, modes.EXTRA, modes.JSON, modes.EXTRA])

    entries = {entry.key: entry.value for entry in spec._to_list()}
    assert entries["debug_modes"] == b"JSON,EXTRA,OTHER"


@mark.parametrize(
    "mode_names",
    [
        ("JSON", "EXTRA", "OTHER"),
        ("EXTRA", "JSON", "OTHER"),
        ("EXTRA", "OTHER", "JSON"),
    ],
)
def test_debug_modes_accept_any_order(extended_debug_spec, mode_names):
    spec = extended_debug_spec
    spec.dump_debug_info(debug_mode=[spec.DebugMode[name] for name in mode_names])

    assert spec.tosa_debug_mode == spec.DebugMode.JSON
    assert spec.debug_modes == {spec.DebugMode[name] for name in mode_names}


@mark.parametrize("mode_name", [None, "JSON", "TOSA"])
def test_tosa_assignment_preserves_additional_modes(extended_debug_spec, mode_name):
    spec = extended_debug_spec
    spec.dump_debug_info([spec.DebugMode.JSON, spec.DebugMode.EXTRA])

    spec.tosa_debug_mode = spec.DebugMode[mode_name] if mode_name else None
    expected = {spec.DebugMode.EXTRA}
    if mode_name:
        expected.add(spec.DebugMode[mode_name])
    assert spec.debug_modes == expected


@mark.parametrize("mode_name", [None, "JSON"])
def test_dump_debug_info_replaces_selection(extended_debug_spec, mode_name):
    spec = extended_debug_spec
    spec.dump_debug_info([spec.DebugMode.TOSA, spec.DebugMode.EXTRA])
    mode = spec.DebugMode[mode_name] if mode_name else None

    assert spec.dump_debug_info(mode) is spec
    assert spec.tosa_debug_mode == mode
    assert spec.debug_modes == ({mode} if mode is not None else set())


def test_dump_debug_info_empty_list_clears_selection(extended_debug_spec):
    spec = extended_debug_spec
    spec.dump_debug_info([spec.DebugMode.TOSA, spec.DebugMode.EXTRA])

    assert spec.dump_debug_info([]) is spec
    assert spec.tosa_debug_mode is None
    assert not spec.debug_modes


@mark.parametrize("debug_mode", list(TosaCompileSpec.DebugMode))
@mark.parametrize("artifact_path", [None, ""])
def test_debug_modes_require_artifact_path(debug_mode, artifact_path):
    spec = TosaCompileSpec("TOSA-1.0+INT").dump_intermediate_artifacts_to(artifact_path)
    spec.dump_debug_info(debug_mode)

    with raises(ValueError, match="dump_intermediate_artifacts_to"):
        spec._to_list()
