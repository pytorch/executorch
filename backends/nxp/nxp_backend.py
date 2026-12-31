# Copyright 2024-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

#
# Main implementation of AoT flow to partition and preprocess for Neutron target
# backends.
#

import logging
import os
import struct
import tempfile
from contextlib import contextmanager
from typing import final

import numpy as np
import torch
from executorch.backends.nxp.backend.compile_spec_defaults import DEFAULT_COMPILE_SPEC
from executorch.backends.nxp.backend.custom_delegation_options import (
    CustomDelegationOptions,
)
from executorch.backends.nxp.backend.data_format import DataFormat
from executorch.backends.nxp.backend.edge_program_converter import (
    EdgeProgramToIRConverter,
)
from executorch.backends.nxp.backend.ir.conversion_config import ConversionConfig
from executorch.backends.nxp.backend.neutron_compiler_manager import (
    NeutronCompilerManager,
)

from executorch.backends.nxp.backend.neutron_map import NeutronMap
from executorch.backends.nxp.backend.neutron_target_spec import NeutronTargetSpec
from executorch.backends.nxp.neutron_node_extraction import (
    extract_artifacts_from_neutron_node,
    NeutronNodeArtifacts,
)
from executorch.exir.backend.backend_details import BackendDetails, PreprocessResult
from executorch.exir.backend.compile_spec_schema import CompileSpec
from torch.export.exported_program import ExportedProgram

logger = logging.getLogger(__name__)

# Aten dialect operators that are allowed to be in the edge dialect model. These operators are usually created by a
#  transform pass or by a prevented operator decomposition during lowering to edge.
core_aten_ops_exception_list = [
    torch.ops.aten.prelu.default,
]

# Aten operators that must be preserved (not decomposed) during lowering to the edge dialect, because the Neutron
# backend can handle them natively.
default_preserve_ops = [
    torch.ops.aten.hardswish.default,
    torch.ops.aten.pad.default,
    torch.ops.aten.prelu.default,
]


class NeutronCompileSpecBuilder:
    config: NeutronTargetSpec

    def __init__(self):
        self.compile_spec: list[CompileSpec] = []
        self.compiler_flags = []
        self.output_format = None
        self.intermediates_dir = None
        self.operators_not_to_delegate: list[str] = []
        self.use_neutron_for_format_conversion = (
            DEFAULT_COMPILE_SPEC.use_neutron_for_format_conversion
        )
        self.fetch_constants_to_sram = DEFAULT_COMPILE_SPEC.fetch_constants_to_sram
        self.dump_kernel_selection_code = (
            DEFAULT_COMPILE_SPEC.dump_kernel_selection_code
        )
        self.use_profiling = DEFAULT_COMPILE_SPEC.use_profiling
        self.use_sequencer = DEFAULT_COMPILE_SPEC.use_sequencer

    def _replace_colons(self, operator: str) -> str:
        """
        Replace '::' with '_'
        """
        return operator.replace("::", "_")

    def neutron_compile_spec(
        self,
        config: str,
        intermediates_dir: str | None = None,
        extra_flags: str | None = None,
        operators_not_to_delegate: list[str] | None = None,
        use_neutron_for_format_conversion: bool = DEFAULT_COMPILE_SPEC.use_neutron_for_format_conversion,
        fetch_constants_to_sram: bool = DEFAULT_COMPILE_SPEC.fetch_constants_to_sram,
        dump_kernel_selection_code: bool = DEFAULT_COMPILE_SPEC.dump_kernel_selection_code,
        use_profiling: bool = DEFAULT_COMPILE_SPEC.use_profiling,
        use_sequencer: bool = DEFAULT_COMPILE_SPEC.use_sequencer,
    ) -> "NeutronCompileSpecBuilder":
        """Generate compile spec for Neutron NPU

        :param config: Neutron accelerator configuration, e.g. "imxrt700"
        :param intermediates_dir: Directory to store intermediate artifact files.
        :param extra_flags: Extra flags for the Neutron compiler
        :param operators_not_to_delegate: List of operators that will not be delegated
        :param use_neutron_for_format_conversion: If True, the EdgeProgramToIRConverter will insert `Transpose` ops to
                                                ensure that the IO matches the executorch partition, which will be
                                                delegated to Neutron.
        :param fetch_constants_to_sram: If True, the Neutron Compiler will insert microinstructions to prefetch weights
                                     from FLASH to SRAM. This should be used when the whole model does not fit into SRAM.
                                     Applies to Neutron-C targets only, it is ignored for Neutron-S targets.
        :param dump_kernel_selection_code: Whether Neutron Compiler dumps kernel selection code.
        :param use_profiling: If true Neutron Compiler will enable profiling for neutron delegated model
        :param use_sequencer: If True, the Neutron Compiler will generate the model in sequencer mode.
        :return: self for method chaining
        """

        self.config = NeutronTargetSpec(config)
        self.intermediates_dir = intermediates_dir

        assert (
            self.output_format is None
        ), f"Output format already set to f{self.output_format}"
        self.output_format = "tflite"
        self.compiler_flags = []

        if extra_flags is not None:
            self.compiler_flags.append(extra_flags)

        if operators_not_to_delegate is not None:
            self.operators_not_to_delegate = [
                self._replace_colons(op) for op in operators_not_to_delegate
            ]

        self.use_neutron_for_format_conversion = use_neutron_for_format_conversion
        self.fetch_constants_to_sram = fetch_constants_to_sram
        self.dump_kernel_selection_code = dump_kernel_selection_code
        self.use_profiling = use_profiling
        self.use_sequencer = use_sequencer

        return self

    def build(self):
        """
        Generate a list of compile spec objects from the builder
        """
        if self.output_format == "tflite":
            self.compile_spec += [
                CompileSpec("output_format", "tflite".encode()),
                CompileSpec("compile_flags", " ".join(self.compiler_flags).encode()),
                CompileSpec("target", self.config.get_name().encode()),
                CompileSpec("intermediates_dir", f"{self.intermediates_dir}".encode()),
                CompileSpec(
                    "operators_not_to_delegate",
                    ",".join(self.operators_not_to_delegate).encode(),
                ),
                CompileSpec(
                    "use_neutron_for_format_conversion",
                    f"{self.use_neutron_for_format_conversion}".encode(),
                ),
                CompileSpec(
                    "fetch_constants_to_sram",
                    f"{self.fetch_constants_to_sram}".encode(),
                ),
                CompileSpec(
                    "dump_kernel_selection_code",
                    f"{self.dump_kernel_selection_code}".encode(),
                ),
                CompileSpec(
                    "use_profiling",
                    f"{self.use_profiling}".encode(),
                ),
                CompileSpec(
                    "use_sequencer",
                    f"{self.use_sequencer}".encode(),
                ),
            ]

        return self.compile_spec


def generate_neutron_compile_spec(
    config: str,  # The target platform. For example "imxrt700".
    system_config: str | None = None,
    extra_flags: str | None = None,
    intermediates_dir: str | None = None,
    operators_not_to_delegate: list[str] | None = None,
    use_neutron_for_format_conversion: bool = DEFAULT_COMPILE_SPEC.use_neutron_for_format_conversion,
    fetch_constants_to_sram: bool = DEFAULT_COMPILE_SPEC.fetch_constants_to_sram,
    dump_kernel_selection_code: bool = DEFAULT_COMPILE_SPEC.dump_kernel_selection_code,
    use_profiling: bool = DEFAULT_COMPILE_SPEC.use_profiling,
    use_sequencer: bool = DEFAULT_COMPILE_SPEC.use_sequencer,
) -> list[CompileSpec]:
    return (
        NeutronCompileSpecBuilder()
        .neutron_compile_spec(
            config,
            intermediates_dir=intermediates_dir,
            extra_flags=extra_flags,
            operators_not_to_delegate=operators_not_to_delegate,
            use_neutron_for_format_conversion=use_neutron_for_format_conversion,
            fetch_constants_to_sram=fetch_constants_to_sram,
            dump_kernel_selection_code=dump_kernel_selection_code,
            use_profiling=use_profiling,
            use_sequencer=use_sequencer,
        )
        .build()
    )


def get_compile_spec_value(
    compile_specs: list[CompileSpec], key: str, default: str | None = None
) -> str | None:
    """Get the value of a compile spec with the given key.

    :param compile_specs: Compile specs to search through.
    :param key: Key of the compile spec to look for.
    :param default: Value to use when the compile spec is not present or holds the encoded `None`.
    :return: The decoded value, or `default`.
    """
    for spec in compile_specs:
        if spec.key == key:
            value = spec.value.decode()
            return default if value == "None" else value

    return default


def get_compile_spec_bool_value(
    compile_specs: list[CompileSpec], key: str, default: bool
) -> bool:
    """Get the value of a boolean compile spec with the given key.

    :param compile_specs: Compile specs to search through.
    :param key: Key of the compile spec to look for.
    :param default: Value to use when the compile spec is not present or does not hold a boolean.
    :return: The boolean value of the compile spec.
    """
    match get_compile_spec_value(compile_specs, key):
        case "True":
            return True
        case "False":
            return False
        case _:
            return default


@contextmanager
def capture_fd_output():
    tmp = tempfile.TemporaryFile()

    # Save original stdout / stderr
    original_stdout_fd = os.dup(1)
    original_stderr_fd = os.dup(2)

    try:
        # Redirect fd=1 and fd=2 to temp file
        os.dup2(tmp.fileno(), 1)
        os.dup2(tmp.fileno(), 2)

        yield tmp  # give access to the temp file

    finally:
        # Restore original fds
        os.dup2(original_stdout_fd, 1)
        os.dup2(original_stderr_fd, 2)

        os.close(original_stdout_fd)
        os.close(original_stderr_fd)


@final
class NeutronBackend(BackendDetails):

    @staticmethod
    def preprocess(  # noqa C901
        edge_program: ExportedProgram,
        compile_spec: list[CompileSpec],
    ) -> PreprocessResult:
        logger.debug(f"NeutronBackend preprocessing graph:\n{edge_program.graph}")

        binary = bytes()
        output_format = get_compile_spec_value(compile_spec, "output_format", "")
        target = get_compile_spec_value(compile_spec, "target", "")
        intermediates_dir = get_compile_spec_value(compile_spec, "intermediates_dir")

        use_neutron_for_format_conversion = get_compile_spec_bool_value(
            compile_spec,
            "use_neutron_for_format_conversion",
            DEFAULT_COMPILE_SPEC.use_neutron_for_format_conversion,
        )
        dump_kernel_selection_code = get_compile_spec_bool_value(
            compile_spec,
            "dump_kernel_selection_code",
            DEFAULT_COMPILE_SPEC.dump_kernel_selection_code,
        )
        fetch_constants_to_sram = get_compile_spec_bool_value(
            compile_spec,
            "fetch_constants_to_sram",
            DEFAULT_COMPILE_SPEC.fetch_constants_to_sram,
        )
        use_profiling = get_compile_spec_bool_value(
            compile_spec, "use_profiling", DEFAULT_COMPILE_SPEC.use_profiling
        )
        use_sequencer = get_compile_spec_bool_value(
            compile_spec, "use_sequencer", DEFAULT_COMPILE_SPEC.use_sequencer
        )

        # Check that the output format is set in the compile spec
        if not output_format:
            raise RuntimeError("output format is required")

        if intermediates_dir is not None:
            # The directory should already exist, because `NeutronPartitioner.partition()` runs first and creates it.
            # Defensive measure: Created here as well.
            try:
                os.makedirs(intermediates_dir, exist_ok=True)
            except OSError as e:
                raise type(e)(
                    f"{e} `intermediates_dir` is not a directory path."
                ) from e

        for node in edge_program.graph.nodes:
            if node.op == "call_function":
                logger.debug(f"Operator to be processed: {node.target}")

        # Serialize and return the program.
        if output_format == "tflite":
            # Some of the nodes do not have delegation_tag, find any node with delegation tag.
            delegation_tag = None
            for n in edge_program.graph.nodes:
                if "delegation_tag" in n.meta.keys():
                    delegation_tag = n.meta["delegation_tag"]
                    break
            assert delegation_tag is not None

            # Convert the edge program to TFLite.
            conversion_config = ConversionConfig(
                {"use_neutron_for_format_conversion": use_neutron_for_format_conversion}
            )
            (
                tflite_model,
                io_formats,
                edge_to_tflite_map,
            ) = EdgeProgramToIRConverter().convert_program(
                edge_program,
                neutron_target_spec=NeutronTargetSpec(target),
                conversion_config=conversion_config,
                custom_delegation_options=CustomDelegationOptions(),
            )

            with capture_fd_output() as tmp:
                neutron_model = NeutronCompilerManager(
                    dump_kernel_selection_code
                ).compile(
                    tflite_model,
                    target,
                    delegation_tag,
                    fetch_constants_to_sram,
                    use_profiling,
                    use_sequencer,
                )
                tmp.seek(0)
                log_output = tmp.read().decode()
            # Get mapping from tflite to neutron
            map = NeutronMap(log_output, edge_to_tflite_map)
            neutron_to_edge_map = map.get_neutron_to_edge_map()

            # Dump the tflite file if intermediates_dir is set
            if intermediates_dir is not None:
                logger.debug(
                    f"Serializing converted graph with tag {delegation_tag} to {intermediates_dir}"
                )
                with open(
                    os.path.join(intermediates_dir, f"{delegation_tag}_pure.et.tflite"),
                    "wb",
                ) as f:
                    f.write(bytes(tflite_model))
                with open(
                    os.path.join(
                        intermediates_dir, f"{delegation_tag}_neutron.et.tflite"
                    ),
                    "wb",
                ) as f:
                    f.write(bytes(neutron_model))

            binary = PayloadComposer().get_binary_payload(io_formats, neutron_model)
        else:
            raise RuntimeError(f"Unknown format {output_format}")

        return PreprocessResult(
            processed_bytes=binary, debug_handle_map=neutron_to_edge_map
        )


class PayloadComposer:
    ALIGNMENT = 16

    def _padding_format_string_for_array(self, array: np.ndarray) -> str:
        """Create a padding format string for the given array, which will add 0s at the end for correct alignment.
        E.g. the string '10x' represents adding 10 bytes of '0' padding.
        """
        assert array.dtype == np.dtype("uint8")

        overflow = array.size % self.ALIGNMENT
        if overflow == 0:
            return ""

        # Overflow 1 means padding 15, so use `alignment - overflow` padding.
        return f"{self.ALIGNMENT - overflow}x"

    def _format_string_for_array(self, array: np.ndarray) -> str:
        """Create a format string which will represent the provided array. It also handles the necessary alignment.
        E.g. for array [1,2,3] we get '3s13x', because '3s' means string of 3 bytes, and `13x` means adding 13 bytes
         of '0' padding at the end (for 16B alignment).
        """
        assert array.dtype == np.dtype("uint8")

        return f"{array.size}s{self._padding_format_string_for_array(array)}"

    def _create_payload_header(
        self, io_formats: dict[str, list[DataFormat]], neutron_artifacts
    ) -> np.ndarray:
        """
        Create bytes header for returned payload. It contains information about
        input and output tensor formats. Tensors are ordered based on graph signature
        of ExportedProgram. Header schema:

        +----------------------------+-----------------------------+------------------------+
        | Neutron inputs length (1B) | Neutron outputs length (1B) | Input args length (1B) |
        +----------------------------+-----------+-----------------+------------------------+
        | 1st input tensor format (1B)           | [nth* input tensor format (1B)]          |
        +----------------------------------------+------------------------------------------+
        | 1st output tensor format (1B)          | [nth* output tensor format (1B)]         |
        +----------------------------------------+------------------------------------------+
        | 1st input map (1B)                     | [nth* input map (1B)]                    |
        +----------------------------------------+------------------------------------------+
        | 1st output map (1B)                    | [nth* output map (1B)]                   |
        +----------------------------------------+------------------------------------------+
        | Payload version (1B)                                                              |
        +-----------------------------------------------------------------------------------+

        :param io_formats: IO tensors formats.
        :return: Bytes representation of payload header.
        """
        inputs = io_formats["inputs"]
        outputs = io_formats["outputs"]

        assert (
            len(neutron_artifacts.input_indices) < 256
        ), "Models with more than 255 inputs are not supported."
        assert (
            len(neutron_artifacts.output_indices) < 256
        ), "Models with more than 255 outputs are not supported."

        header_data = [len(neutron_artifacts.input_indices)]
        header_data.append(len(neutron_artifacts.output_indices))
        header_data.append(len(inputs))

        for input_name in neutron_artifacts.input_names:
            try:
                header_data.append(
                    1 if inputs[input_name.decode()] == DataFormat.CHANNELS_LAST else 0
                )
            except KeyError:
                raise AssertionError(
                    f"Input tensor `{input_name.decode()}` not found in the converted model."
                )

        for output_name in neutron_artifacts.output_names:
            try:
                header_data.append(
                    1
                    if outputs[output_name.decode()] == DataFormat.CHANNELS_LAST
                    else 0
                )
            except KeyError:
                raise AssertionError(
                    f"Output tensor `{output_name.decode()}` not found in the converted model."
                )

        header_data.extend(neutron_artifacts.input_indices)
        header_data.extend(neutron_artifacts.output_indices)
        header_data.append(neutron_artifacts.payload_version)

        # noinspection PyTypeChecker
        return np.array(header_data, dtype=np.uint8)

    def _pack_with_alignment(
        self, header: np.ndarray, neutron_artifacts: NeutronNodeArtifacts
    ) -> bytes:
        """
        Packs provided data into serialized binary data of the following C struct:
         struct NeutronBinary {
             uint8[] header;
             uint8[] microcode;
             uint8[] weights;
             uint8[] kernels;
         }
        The individual components must be aligned to 16 bytes.
        """

        return struct.pack(
            self._format_string_for_array(header)
            + self._format_string_for_array(neutron_artifacts.microcode)
            + self._format_string_for_array(neutron_artifacts.weights)
            + self._format_string_for_array(neutron_artifacts.kernels),
            header.tobytes(),
            neutron_artifacts.microcode.tobytes(),
            neutron_artifacts.weights.tobytes(),
            neutron_artifacts.kernels.tobytes(),
        )

    def get_binary_payload(
        self, io_formats: dict[str, list[DataFormat]], neutron_model
    ) -> bytes:
        """
        Get binary payload for provided input/output tensor formats and neutron_model. Returned data have
        following structure:

        +----------------------------------------------------------------------------------------------------------------+
        |                                            16 bytes aligned blocks                                             |
        +================================================================================================================+
        |                                                     Header                                                     |
        +----------------------------------------------------------------------------------------------------------------+
        |                                                Neutron microcode                                               |
        +----------------------------------------------------------------------------------------------------------------+
        |                                                 Neutron weights                                                |
        +----------------------------------------------------------------------------------------------------------------+
        |                                                 Neutron kernels                                                |
        +----------------------------------------------------------------------------------------------------------------+

        Tensor format definition: '0x1' == CHANNELS_LAST, '0x0' == FORMATLESS (no format).

        :param io_formats: Dictionary with keys 'inputs' and 'outputs' that contains dictionaries
            mapping tensor name to DataFormat.
        :param neutron_model: Neutron model with single NeutronGraph node.
        :return: 16 bytes aligned binary payload.
        """
        # Extract the Neutron microcode, weights and kernels from the Neutron Node in the `neutron_model`.
        neutron_artifacts = extract_artifacts_from_neutron_node(neutron_model)

        header = self._create_payload_header(io_formats, neutron_artifacts)

        return self._pack_with_alignment(header, neutron_artifacts)
