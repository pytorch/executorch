# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


#
# Main implementation of AoT flow to partition and preprocess for VGF target
# backends. This flow converts via TOSA, to an encoding of TOSA known as VGF
# this form is used where the final JIT compile is performed on target (in the
# runtime delegate executorch::runtime::BackendInterface::init
#
"""Ahead-of-time Arm VGF backend built on the shared TOSA pipeline."""

import logging
import os  # nosec B404 - used alongside subprocess for tool invocation
import re
import shlex
import shutil
import subprocess  # nosec B404 - required to drive external converter CLI
import tempfile
from dataclasses import dataclass
from typing import Any, final, List

from executorch.backends.arm._passes import (
    DecomposeGroupedConvPass,
    DecomposeQuantNodesPass,
    EnsureUniqueOutputNodesPass,
    InsertRescaleInt32Pass,
    RewriteConvPass,
)
from executorch.backends.arm._passes.arm_pass_manager import (
    _registered_pass_insertions,
    PassInsertions,
    register_pass_insertions_before,
)
from executorch.backends.arm.common.debug import (
    preprocess_arm_multimethod,
    TosaDebugArtifact,
)
from executorch.backends.arm.common.source_handles import annotate_partition
from executorch.backends.arm.tosa.backend import (
    arm_get_first_delegation_tag,
    TOSABackend,
)
from executorch.backends.arm.vgf._passes import (
    DecomposeVgfDepthwiseConv1dPass,
    FuseGridSamplerFlowOffsetPass,
    GroupIndependentCustomShadersPass,
    InsertGridSamplerGridDequantPass,
    RewriteCustomSDPAToTosaCustomPass,
    RewriteGridSamplerToTosaCustomPass,
)

from executorch.backends.arm.vgf.compile_spec import VgfCompileSpec
from executorch.backends.arm.vgf.debug_handle_map import read_vgf_debug_handle_map
from executorch.backends.arm.vgf.model_converter import (
    model_converter_env,
    require_model_converter_executable,
)
from executorch.exir.backend.backend_details import BackendDetails, PreprocessResult
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind, InputSpec, OutputKind, OutputSpec

# debug functionality
logger = logging.getLogger(__name__)

STATUS_OK = "PASS"
STATUS_FAIL = "FAIL"
VGF_BACKEND_NAME = "VgfBackend"
MUTABLE_BUFFER_PAIRS_KEY = "mutable_buffer_pairs"
MUTABLE_BUFFER_OWNERSHIP_KEY = "vgf_partitioned_mutable_buffer"
_SUPPORTED_TOSA_CUSTOM_DOMAINS = frozenset({"com.arm.VulkanCustomShader"})


@dataclass(frozen=True)
class VgfRuntimeEnvironmentCheck:
    """One VGF runtime backend environment preflight result.

    This lives next to the Python VGF backend name and backend implementation,
    while importing the actual ExecuTorch runtime lazily so AoT import behavior
    remains unchanged.

    """

    name: str
    status: str
    detail: str
    action: str | None = None

    @property
    def ok(self) -> bool:
        """Return True when the check did not fail."""
        return self.status != STATUS_FAIL

    def to_dict(self) -> dict[str, str | None]:
        """Return the check as a JSON-serializable dictionary."""
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "action": self.action,
        }


def _load_runtime() -> Any:
    from executorch.runtime import Runtime

    return Runtime.get()


def check_vgf_runtime_backend_environment() -> VgfRuntimeEnvironmentCheck:
    """Check whether the installed runtime exposes the VGF backend."""
    try:
        runtime = _load_runtime()
    except Exception as exc:
        return VgfRuntimeEnvironmentCheck(
            "VGF runtime backend",
            STATUS_FAIL,
            f"Could not initialize executorch.runtime.Runtime: {exc}",
            "Install or rebuild ExecuTorch with runtime pybindings. For source "
            "builds, enable the VGF runtime backend and reinstall the package.",
        )

    try:
        registered_backend_names = list(
            runtime.backend_registry.registered_backend_names
        )
        is_available = runtime.backend_registry.is_available(
            backend_name=VGF_BACKEND_NAME
        )
    except Exception as exc:
        return VgfRuntimeEnvironmentCheck(
            "VGF runtime backend",
            STATUS_FAIL,
            f"Runtime backend registry query failed: {exc}",
            "Reinstall or rebuild ExecuTorch with backend registry pybindings.",
        )

    if is_available:
        return VgfRuntimeEnvironmentCheck(
            "VGF runtime backend",
            STATUS_OK,
            f"{VGF_BACKEND_NAME} is available in the runtime backend registry.",
        )

    rendered = ", ".join(registered_backend_names[:20])
    if len(registered_backend_names) > 20:
        rendered += ", ..."

    return VgfRuntimeEnvironmentCheck(
        "VGF runtime backend",
        STATUS_FAIL,
        f"{VGF_BACKEND_NAME} is not available. Registered backends: "
        f"{rendered or '<none>'}.",
        "Use a runtime build/package that includes the VGF backend. For source "
        "builds, configure with -DEXECUTORCH_BUILD_VGF=ON and reinstall.",
    )


def _register_pass_before(target_pass_type: type, pass_: ExportPass) -> None:
    existing_insertions = _registered_pass_insertions.get(target_pass_type)
    if existing_insertions is not None and any(
        isinstance(existing_pass, type(pass_))
        for existing_pass in existing_insertions.before_passes
    ):
        return
    register_pass_insertions_before(target_pass_type, [pass_])


def _register_vgf_rewrite_passes() -> None:
    """Register VGF-only lowering passes."""
    _register_pass_before(DecomposeGroupedConvPass, DecomposeVgfDepthwiseConv1dPass())
    _register_pass_before(DecomposeQuantNodesPass, InsertGridSamplerGridDequantPass())
    _register_pass_before(
        InsertRescaleInt32Pass,
        FuseGridSamplerFlowOffsetPass(),
    )
    _register_pass_before(RewriteConvPass, RewriteCustomSDPAToTosaCustomPass())
    _register_pass_before(RewriteConvPass, RewriteGridSamplerToTosaCustomPass())
    _register_pass_before(
        EnsureUniqueOutputNodesPass, GroupIndependentCustomShadersPass()
    )


def _snapshot_registered_pass_insertions() -> dict[type, PassInsertions]:
    return {
        pass_type: PassInsertions(
            before_passes=list(insertions.before_passes),
            after_passes=list(insertions.after_passes),
        )
        for pass_type, insertions in _registered_pass_insertions.items()
    }


def _restore_registered_pass_insertions(
    snapshot: dict[type, PassInsertions],
) -> None:
    _registered_pass_insertions.clear()
    _registered_pass_insertions.update(snapshot)


def _iter_export_graph_modules(
    edge_program: ExportedProgram,
) -> list[tuple[str, Any]]:
    graph_module = edge_program.graph_module
    if graph_module is None or not hasattr(graph_module, "named_modules"):
        return []

    result: list[tuple[str, Any]] = []
    seen: set[int] = set()
    for module_name, module in graph_module.named_modules():
        if not hasattr(module, "graph"):
            continue
        module_id = id(module)
        if module_id in seen:
            continue
        seen.add(module_id)
        result.append((module_name or "<root>", module))
    return result


def _unsupported_tosa_custom_domains(edge_program: ExportedProgram) -> list[str]:
    unsupported: list[str] = []
    for module_name, graph_module in _iter_export_graph_modules(edge_program):
        for node in graph_module.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target != exir_ops.backend.tosa.CUSTOM.default:
                continue
            domain_name = node.kwargs.get("domain_name")
            if domain_name in _SUPPORTED_TOSA_CUSTOM_DOMAINS:
                continue
            operator_name = node.kwargs.get("operator_name", "<unknown>")
            unsupported.append(
                f"{operator_name} [{domain_name}] in graph module {module_name}"
            )
    return unsupported


def _validate_vgf_custom_domains(edge_program: ExportedProgram) -> None:
    unsupported = _unsupported_tosa_custom_domains(edge_program)
    if not unsupported:
        return
    rendered = ", ".join(unsupported)
    raise RuntimeError(
        "VGF only supports tosa.CUSTOM with domain_name "
        "'com.arm.VulkanCustomShader'. Unsupported custom op domains: "
        f"{rendered}. The current model-converter rejects generic tosa.CUSTOM "
        "domains before VGF codegen."
    )


@final
class VgfBackend(BackendDetails):
    """BackendDetails subclass for delegation to VGF compatible devices.

    This enables encapsulated TOSA on target device and JIT compilation on
    suitable platforms.

    """

    @staticmethod
    def _compile_tosa_flatbuffer(
        tosa_flatbuffer: bytes,
        compile_spec: VgfCompileSpec,
        tag_name: str = "",
    ) -> bytes:
        """Compile a TOSA flatbuffer into a target-specific binary stream.

        Args:
            tosa_flatbuffer (bytes): Serialized TOSA graph produced by
                ``TOSABackend``.
            compile_spec (VgfCompileSpec): Compile specification providing
                converter flags and artifact paths.
            tag_name (str): Optional suffix used when producing debug outputs.

        Returns:
            bytes: Target-specific VGF binary stream.

        """
        compile_flags = list(compile_spec.compiler_flags)
        if compile_spec.debug_info_enabled and "--emit-debug-info" not in compile_flags:
            compile_flags.append("--emit-debug-info")
        artifact_path = compile_spec._get_intermediate_path()
        # Pass on the TOSA flatbuffer to the vgf compiler.
        binary = vgf_compile(tosa_flatbuffer, compile_flags, artifact_path, tag_name)
        return binary

    @staticmethod
    def _validate_mutable_buffer_contents(edge_program: ExportedProgram) -> None:
        signature = edge_program.graph_signature
        mutated_buffers = set(signature.buffers_to_mutate.values())
        for buffer_name in mutated_buffers:
            buffer = (
                edge_program.constants.get(buffer_name)
                if buffer_name in signature.non_persistent_buffers
                else edge_program.state_dict.get(buffer_name)
            )
            if buffer is None:
                raise ValueError(f"VGF mutable buffer {buffer_name!r} must be present.")
            if buffer.count_nonzero().item() != 0:
                raise ValueError(
                    f"VGF mutable buffer {buffer_name!r} must be zero-initialized."
                )

    @staticmethod
    def _internalize_mutable_buffers(edge_program: ExportedProgram) -> None:
        mutated_buffers = set(edge_program.graph_signature.buffers_to_mutate.values())
        input_specs = [
            (
                InputSpec(InputKind.USER_INPUT, spec.arg, None)
                if spec.kind == InputKind.BUFFER and spec.target in mutated_buffers
                else spec
            )
            for spec in edge_program.graph_signature.input_specs
        ]
        input_specs.sort(key=lambda spec: spec.kind == InputKind.USER_INPUT)
        edge_program.graph_signature.input_specs = input_specs

        nodes_by_name = {
            node.name: node
            for node in edge_program.graph.nodes
            if node.op == "placeholder"
        }
        first_operation = next(
            node for node in edge_program.graph.nodes if node.op != "placeholder"
        )
        for spec in input_specs:
            first_operation.prepend(nodes_by_name[spec.arg.name])

        edge_program.graph_signature.output_specs = [
            (
                OutputSpec(OutputKind.USER_OUTPUT, spec.arg, None)
                if spec.kind == OutputKind.BUFFER_MUTATION
                else spec
            )
            for spec in edge_program.graph_signature.output_specs
        ]
        edge_program.graph_module.recompile()

    @staticmethod
    def _serialize_mutable_buffer_pairs(
        edge_program: ExportedProgram, mutable_buffer_ids: dict[str, int]
    ) -> bytes:
        input_positions: dict[str, int] = {}
        sequence_input = 0
        for spec in edge_program.graph_signature.input_specs:
            if spec.kind == InputKind.USER_INPUT or (
                spec.kind == InputKind.BUFFER and spec.target in mutable_buffer_ids
            ):
                if spec.target in mutable_buffer_ids:
                    input_positions[spec.target] = sequence_input
                sequence_input += 1

        output_positions = {
            spec.target: position
            for position, spec in enumerate(edge_program.graph_signature.output_specs)
            if spec.kind == OutputKind.BUFFER_MUTATION
            and spec.target in mutable_buffer_ids
        }
        pairs = [
            f"{buffer_id}:{input_positions[name]}:{output_positions[name]}"
            for name, buffer_id in sorted(
                mutable_buffer_ids.items(), key=lambda item: item[1]
            )
        ]
        return ",".join(pairs).encode()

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
        """Lower the exported program and compile it for a VGF target.

        Args:
            edge_program (ExportedProgram): Program to lower to VGF.
            compile_specs (List[CompileSpec]): Serialized VGF compile specs
                supplied by the frontend.

        Returns:
            PreprocessResult: Result containing the compiled VGF binary.

        """
        return VgfBackend._preprocess(edge_program, compile_specs, None)

    @staticmethod
    def _preprocess(
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
        debug_artifact: TosaDebugArtifact | None,
    ) -> PreprocessResult:
        """Lower one partition with optional TOSA debug naming information."""
        logger.debug(f"{VgfBackend.__name__} preprocess")

        insertions_snapshot = _snapshot_registered_pass_insertions()
        try:
            _register_vgf_rewrite_passes()
            compile_spec = VgfCompileSpec._from_list(compile_specs)
            owns_mutable_buffers = any(
                spec.key == MUTABLE_BUFFER_OWNERSHIP_KEY and spec.value == b"1"
                for spec in compile_specs
            )
            compile_specs[:] = [
                spec
                for spec in compile_specs
                if spec.key
                not in (MUTABLE_BUFFER_PAIRS_KEY, MUTABLE_BUFFER_OWNERSHIP_KEY)
            ]
            mutable_buffer_ids: dict[str, int] = {}
            if compile_spec.alias_buffer_mutations:
                mutable_buffer_ids = {
                    name: index
                    for index, name in enumerate(
                        sorted(
                            set(edge_program.graph_signature.buffers_to_mutate.values())
                        )
                    )
                }
                if mutable_buffer_ids:
                    if not owns_mutable_buffers:
                        raise ValueError(
                            "VGF mutable buffer aliasing requires VgfPartitioner "
                            "to transfer buffer ownership."
                        )
                    compile_specs.append(
                        CompileSpec(
                            MUTABLE_BUFFER_PAIRS_KEY,
                            VgfBackend._serialize_mutable_buffer_pairs(
                                edge_program, mutable_buffer_ids
                            ),
                        )
                    )
                    VgfBackend._validate_mutable_buffer_contents(edge_program)
                    VgfBackend._internalize_mutable_buffers(edge_program)
            # deduce TOSA compile_spec from VGF compile spec. We get a new
            # compile spec list, containing only elements relevant for the
            # TOSABackend.
            tosa_compile_spec = TOSABackend.filter_tosa_compile_specs(compile_spec)
            if debug_artifact is not None:
                tosa_compile_spec._debug_artifact = debug_artifact
            # Backends doesn't allow inheritance, as stated in comments in exir/backend/backend_api.py
            # ('All backend implementation are final...'), so use composition instead.
            # preprocess returns the serialized TOSA flatbuffer in .processed_bytes,
            # which can be passed on to next compilation step.
            seeded = compile_spec.debug_info_enabled and annotate_partition(
                edge_program.graph_module
            )
            tosa_preprocess = TOSABackend._preprocess(edge_program, tosa_compile_spec)
            _validate_vgf_custom_domains(edge_program)

            tag_name = arm_get_first_delegation_tag(edge_program.graph_module)

            binary = VgfBackend._compile_tosa_flatbuffer(
                tosa_preprocess.processed_bytes, compile_spec, tag_name
            )
        finally:
            _restore_registered_pass_insertions(insertions_snapshot)

        debug_handle_map = None
        if seeded:
            # Only decoding is optional. Converter and lowering errors must propagate.
            try:
                debug_handle_map = read_vgf_debug_handle_map(binary) or None
            except Exception as exc:
                # The optional native SDK can raise binding-specific exceptions.
                logger.warning(
                    "Could not read VGF provenance for %s: %s", tag_name, exc
                )
            else:
                if debug_handle_map is None:
                    logger.warning(
                        "No VGF provenance for %s despite seeded Edge handles. "
                        "Check Model Converter debug records.",
                        tag_name,
                    )
        return PreprocessResult(
            processed_bytes=binary, debug_handle_map=debug_handle_map
        )


_SAFE_VGF_TAG_NAME_RE = re.compile(r"[A-Za-z0-9_.-]*")


def _validate_tag_name(tag_name: str) -> str:
    """Validate a delegation tag before it is used in an artifact filename.

    Delegation tags originate from graph metadata and must therefore be
    treated as untrusted when they cross into filesystem operations.

    Args:
        tag_name: Delegation tag associated with the compiled partition.

    Returns:
        The unchanged tag when it is safe for use as a filename component.

    Raises:
        ValueError: If the tag contains path traversal, path separators, or
            characters outside the filename allowlist.

    """
    if (
        "/" in tag_name
        or "\\" in tag_name
        or ".." in tag_name
        or _SAFE_VGF_TAG_NAME_RE.fullmatch(tag_name) is None
    ):
        raise ValueError(
            "Invalid VGF delegation tag: only ASCII letters, digits, '_', "
            "'.', and '-' are allowed, and path separators or '..' are "
            "forbidden."
        )

    return tag_name


def _safe_output_path(directory: str, filename: str) -> str:
    """Construct an output path that is confined to ``directory``.

    Both paths are resolved before comparison so traversal components and
    existing symlinks cannot move the resulting path outside the requested
    directory.

    Args:
        directory: Directory that must contain the resulting file.
        filename: Filename to place inside ``directory``.

    Returns:
        Absolute normalized path to the requested output.

    Raises:
        ValueError: If the resulting path escapes ``directory``.

    """
    directory_path = os.path.realpath(directory)
    output_path = os.path.realpath(os.path.join(directory_path, filename))

    try:
        is_contained = (
            os.path.commonpath([directory_path, output_path]) == directory_path
        )
    except ValueError:
        # On Windows, commonpath() also raises when paths reside on different
        # drives. Such a path cannot be contained in the requested directory.
        is_contained = False

    if not is_contained:
        raise ValueError(
            f"VGF output path escapes the intended directory: {filename!r}"
        )

    return output_path


def _format_repro_command(command: List[str]) -> str:
    """Return a shell-safe command string for reproducing converter failures."""
    return " ".join(shlex.quote(arg) for arg in command)


def _copy_failure_artifacts(
    tosa_path: str,
    artifact_path: str | None,
    tag_name: str,
) -> str | None:
    """Copy the failing TOSA input to the artifact directory, if configured.

    Args:
        tosa_path: Temporary TOSA flatbuffer passed to model-converter.
        artifact_path: User-configured intermediate artifact directory.
        tag_name: Optional delegation tag used to disambiguate artifacts.

    Returns:
        Path to the copied TOSA file, or None if no artifact path was configured.

    """
    if not artifact_path:
        return None

    safe_tag_name = _validate_tag_name(tag_name)

    os.makedirs(artifact_path, exist_ok=True)

    suffix = f"_{safe_tag_name}" if safe_tag_name else ""
    failure_tosa_path = _safe_output_path(
        artifact_path,
        f"failed_model_converter_input{suffix}.tosa",
    )
    shutil.copy2(tosa_path, failure_tosa_path)
    return failure_tosa_path


def _replace_converter_input_path(
    conversion_command: List[str],
    input_path: str,
) -> List[str]:
    """Return a converter command that uses a preserved TOSA input path."""
    input_flag_index = conversion_command.index("-i")
    repro_command = list(conversion_command)
    repro_command[input_flag_index + 1] = input_path
    return repro_command


def vgf_compile(
    tosa_flatbuffer: bytes,
    compile_flags: List[str],
    artifact_path: str | None = None,
    tag_name: str = "",
):
    """Invoke the VGF compiler to convert a TOSA flatbuffer.

    Args:
        tosa_flatbuffer (bytes): Serialized TOSA graph produced by
            ``TOSABackend``.
        compile_flags (List[str]): Command-line flags forwarded to
            ``model-converter``.
        artifact_path (str | None): Directory where debug artifacts are saved.
        tag_name (str): Optional suffix used when producing debug outputs.

    Returns:
        bytes: Compiled VGF binary emitted by ``model-converter``.

    """
    # tag_name comes from delegation metadata. Validate it before performing
    # any filesystem operations, including failure-artifact handling.
    safe_tag_name = _validate_tag_name(tag_name)

    with tempfile.TemporaryDirectory() as tmpdir:
        # The TemporaryDirectory already provides uniqueness, so there is no
        # reason to put untrusted delegation metadata in this filename.
        tosaname = "output.tosa"
        tosa_path = _safe_output_path(tmpdir, tosaname)
        with open(tosa_path, "wb") as f:
            f.write(tosa_flatbuffer)

        compile_flags = [f for f in compile_flags if f and f.strip()]
        converter_binary = str(require_model_converter_executable())
        vgf_path = tosa_path + ".vgf"
        conversion_command = [
            converter_binary,
            *compile_flags,
            "-i",
            tosa_path,
            "-o",
            vgf_path,
        ]
        try:
            result = subprocess.run(  # nosec B602, B603 - shell invocation constrained to trusted converter binary with trusted inputs
                conversion_command,
                shell=False,
                check=True,
                capture_output=True,
                env=model_converter_env(),
            )
        except subprocess.CalledProcessError as process_error:
            failure_tosa_path = None
            failure_artifact_error = None

            try:
                failure_tosa_path = _copy_failure_artifacts(
                    tosa_path,
                    artifact_path,
                    safe_tag_name,
                )
            except Exception as artifact_error:
                failure_artifact_error = artifact_error
                logger.warning(
                    "Failed to copy VGF model-converter failure artifacts.",
                    exc_info=True,
                )
            repro_command = (
                _replace_converter_input_path(conversion_command, failure_tosa_path)
                if failure_tosa_path
                else conversion_command
            )
            artifact_note = (
                f"Failure artifact copy failed:\n{failure_artifact_error}\n"
                if failure_artifact_error
                else ""
            )
            raise RuntimeError(
                "Vgf compiler failed.\n"
                f"Repro command:\n  {_format_repro_command(repro_command)}\n"
                f"{artifact_note}"
                f"Stderr:\n{process_error.stderr.decode()}\n"
                f"Stdout:\n{process_error.stdout.decode()}"
            )
        else:
            if len(result.stdout) > 0:
                logger.debug(
                    "model_converter stdout:\n%s",
                    result.stdout.decode(errors="replace"),
                )
            if len(result.stderr) > 0:
                logger.debug(
                    "model_converter stderr:\n%s",
                    result.stderr.decode(errors="replace"),
                )

        if artifact_path:
            os.makedirs(artifact_path, exist_ok=True)

            # Keep delegation metadata out of the temporary converter paths,
            # but preserve it in the persistent debug artifact name. The tag
            # has already been validated above.
            suffix = f"_{safe_tag_name}" if safe_tag_name else ""
            artifact_vgf_path = _safe_output_path(
                artifact_path,
                f"output{suffix}.tosa.vgf",
            )
            logger.info(f"Emitting debug output to: {artifact_vgf_path}")
            shutil.copy2(vgf_path, artifact_vgf_path)

        vgf_bytes = open(vgf_path, "rb").read()
        return vgf_bytes
