# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


#
# Main implementation of AoT flow to partition and preprocess for Arm target
# backends. Converts via TOSA as an intermediate form supported by AoT and
# JIT compiler flows.
#
"""Ahead-of-time Arm Ethos-U backend built on the shared TOSA pipeline."""

import logging
from typing import final, List

from executorch.backends.arm.arm_vela import vela_compile, VelaCompileResult
from executorch.backends.arm.common.debug import (
    preprocess_arm_multimethod,
    TosaDebugArtifact,
)
from executorch.backends.arm.ethosu.compile_spec import EthosUCompileSpec

from executorch.backends.arm.tosa.backend import TOSABackend
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir.backend.backend_details import (
    BackendDetails,
    DelegateScratchSpec,
    PreprocessResult,
)
from executorch.exir.backend.compile_spec_schema import CompileSpec
from torch.export.exported_program import ExportedProgram

# debug functionality
logger = logging.getLogger(__name__)


@final
class EthosUBackend(BackendDetails):
    """BackendDetails subclass for delegation to Ethos-U.

    Reuse TOSA lowering while retaining the Ethos-U target for target-specific
    transformations.

    """

    @staticmethod
    def _compile_tosa_flatbuffer(
        tosa_flatbuffer: bytes,
        compile_spec: EthosUCompileSpec,
    ) -> VelaCompileResult:
        """Compile a TOSA flatbuffer into a target-specific binary stream.

        Args:
            tosa_flatbuffer (bytes): Serialized TOSA graph produced by
                ``TOSABackend``.
            compile_spec (EthosUCompileSpec): Compile specification providing
                Vela flags and intermediate paths.
        Returns:
            VelaCompileResult: Binary stream and external payloads from Vela.

        """
        compile_flags = compile_spec.compiler_flags

        if len(compile_flags) == 0:
            # Not testing for compile_flags correctness here, just that they are
            # present. The compiler will give errors if they are not valid.
            raise RuntimeError(
                "compile_flags are required in the CompileSpec list for EthosUBackend"
            )

        # Vela tooling only supports flatbuffers up to 2 GiB.
        max_flatbuffer_size = 2 * 1024 * 1024 * 1024
        flatbuffer_size = len(tosa_flatbuffer)
        if flatbuffer_size > max_flatbuffer_size:
            raise RuntimeError(
                "TOSA flatbuffer is too large for Vela "
                f"({flatbuffer_size} bytes > {max_flatbuffer_size} bytes limit)."
            )

        # Pass on the TOSA flatbuffer to the vela compiler.
        return vela_compile(
            tosa_flatbuffer,
            compile_flags,
            verbose=logger.isEnabledFor(logging.DEBUG),
            intermediate_path=compile_spec._get_intermediate_path(),
            block_placements=(
                compile_spec.external_block_placements.to_block_placements()
            ),
            max_scratch_size=compile_spec.max_scratch_size,
        )

    @classmethod
    def preprocess_multimethod(
        cls,
        edge_programs: dict[str, list[ExportedProgram]],
        compile_specs: dict[str, list[list[CompileSpec]]],
    ) -> dict[str, list[PreprocessResult]]:
        """Pass each method's identity to the TOSA debug writer."""
        return preprocess_arm_multimethod(cls._preprocess, edge_programs, compile_specs)

    @staticmethod
    def preprocess(
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
    ) -> PreprocessResult:
        """Lower the exported program and compile it for an Ethos-U target.

        Args:
            edge_program (ExportedProgram): Program to lower to Ethos-U.
            compile_specs (List[CompileSpec]): Serialized Ethos-U compile specs
                supplied by the frontend.

        Returns:
            PreprocessResult: Result containing the compiled Ethos-U binary.

        """
        return EthosUBackend._preprocess(edge_program, compile_specs, None)

    @staticmethod
    def _preprocess(
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
        debug_artifact: TosaDebugArtifact | None,
    ) -> PreprocessResult:
        """Lower one partition with optional TOSA debug naming information."""
        logger.debug(f"{EthosUBackend.__name__} preprocess")

        compile_spec = EthosUCompileSpec._from_list(compile_specs)
        tosa_compile_spec = TOSABackend.filter_tosa_compile_specs(compile_spec)
        if debug_artifact is not None:
            tosa_compile_spec._debug_artifact = debug_artifact
        pipeline_config = tosa_compile_spec._get_pass_pipeline_config()
        pipeline_config.large_stride_pool_padding = any(
            flag.lower().startswith("--accelerator-config=ethos-u85-")
            for flag in compile_spec.compiler_flags
        )
        tosa_compile_spec.set_pass_pipeline_config(pipeline_config)
        # Backends doesn't allow inheritance, as stated in comments in exir/backend/backend_api.py
        # ('All backend implementation are final...'), so use composition instead.
        # preprocess returns the serialized TOSA flatbuffer in .processed_bytes,
        # which can be passed on to next compilation step.
        tosa_preprocess = TOSABackend._preprocess(
            edge_program,
            tosa_compile_spec,
        )

        unused_inputs = [
            node.name
            for node in edge_program.graph_module.graph.nodes
            if node.op == "placeholder"
            and not node.users
            and node.name in edge_program.graph_signature.user_inputs
        ]
        if unused_inputs:
            raise RuntimeError(
                "A delegate input is not used after lowering, for example an "
                "input that only gives its shape to zeros_like or full_like, or "
                "that copy_ overwrites. Vela removes unused inputs, but the "
                "Ethos-U runtime binds delegate arguments by position, so this "
                f"delegate would compute on the wrong tensors. Unused: {unused_inputs}"
            )

        compile_result = EthosUBackend._compile_tosa_flatbuffer(
            tosa_preprocess.processed_bytes, compile_spec
        )
        scratch_specs = (
            [
                DelegateScratchSpec(
                    nbytes=compile_result.scratch_size,
                    label="ethosu_scratch",
                )
            ]
            if compile_result.scratch_size > 0 and compile_spec.plan_delegate_scratch
            else []
        )
        if not compile_result.external_blocks:
            return PreprocessResult(
                processed_bytes=compile_result.processed_bytes,
                scratch_specs=scratch_specs,
                _delegate_info_meta={"vela_io": compile_result.io_layout},
            )

        data_store = NamedDataStore()
        for external_block in compile_result.external_blocks:
            data_store.add_named_data(
                external_block.key,
                external_block.payload,
                alignment=external_block.alignment,
                external_tag=external_block.placement,
            )
        return PreprocessResult(
            processed_bytes=compile_result.processed_bytes,
            data_store_output=data_store.get_named_data_store_output(),
            scratch_specs=scratch_specs,
            _delegate_info_meta={"vela_io": compile_result.io_layout},
        )
