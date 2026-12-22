# Copyright 2023-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


#
# Main implementation of AoT flow to partition and preprocess for Arm target
# backends. Converts via TOSA as an intermediate form supported by AoT and
# JIT compiler flows.
#

import json
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from executorch.backends.arm.common.pipeline_config import (
    ArmPassPipelineConfig,
    SoftmaxDecompositionConfig,
)
from executorch.backends.arm.tosa import TosaSpecification
from executorch.exir.backend.compile_spec_schema import CompileSpec


@dataclass(init=False)
class ArmCompileSpec(ABC):
    """Base compile specification for Arm backend targets."""

    class DebugMode(Enum):
        """Debug artifact formats emitted during Arm lowering."""

        JSON = 1
        TOSA = 2
        PASS_HTML = 3
        PASS_TEXT = 4

    tosa_spec: TosaSpecification
    compiler_flags: list[str] = field(default_factory=list)
    path_for_intermediates: str | None = None
    debug_modes: frozenset[DebugMode] = field(default_factory=frozenset)
    preserve_io_quantization: bool = False
    tosa_dev_mode: bool | None = None

    _TOSA_SPEC_KEY = "tosa_spec"
    _COMPILE_FLAGS_KEY = "compile_flags"
    _OUTPUT_FORMAT_KEY = "output_format"
    _DEBUG_ARTIFACT_KEY = "debug_artifact_path"
    _LEGACY_DEBUG_MODE_KEY = "dump_debug_info"
    _DEBUG_MODES_KEY = "debug_modes"
    _TRANSFORM_PIPELINE_CONFIG_KEY = "transform_pipeline_config"
    _PRESERVE_IO_QUANT_KEY = "preserve_io_quantization"
    _TOSA_DEV_MODE = "tosa_sw_dev_mode"

    def _set_compile_specs(  # nosec B107
        self,
        tosa_spec: TosaSpecification,
        compiler_flags: list[str],
        path_for_intermediates: str | None = None,
        tosa_debug_mode: DebugMode | None = None,
        pipeline_config: ArmPassPipelineConfig | None = None,
        preserve_io_quantization: bool = False,
        tosa_dev_mode: bool | None = None,
    ):
        """Set all values of dataclass directly."""
        self.tosa_spec = tosa_spec
        self.compiler_flags = compiler_flags
        self.path_for_intermediates = path_for_intermediates
        self.debug_modes = (
            frozenset() if tosa_debug_mode is None else frozenset({tosa_debug_mode})
        )
        self._pipeline_config = pipeline_config
        self.preserve_io_quantization = preserve_io_quantization
        self._warn_if_redundant_preserve_io_quantization()
        self.tosa_dev_mode = tosa_dev_mode

    @classmethod
    def _from_list(cls, compile_specs: list[CompileSpec]):  # noqa: C901
        tosa_spec: TosaSpecification | None = None
        output_format: str | None = None
        compiler_flags: list[str] | None = None
        path_for_intermediates: str | None = None
        tosa_debug_mode: ArmCompileSpec.DebugMode | None = None
        debug_modes: list[ArmCompileSpec.DebugMode] | None = None
        pipeline_config: ArmPassPipelineConfig | None = None
        preserve_io_quantization: bool = False
        tosa_dev_mode: bool | None = None
        unknown_specs: dict[str, str] = {}
        for spec in compile_specs:
            key = spec.key
            val = (
                spec.value.decode()
                if isinstance(spec.value, (bytes, bytearray))
                else spec.value
            )
            if key == ArmCompileSpec._TOSA_SPEC_KEY:
                if tosa_spec is not None:
                    raise ValueError("More than one tosa_spec entry in compile spec.")
                tosa_spec = TosaSpecification.create_from_string(val)
            elif key == ArmCompileSpec._COMPILE_FLAGS_KEY:
                if compiler_flags is not None:
                    raise ValueError(
                        "More than one compiler flags entry in compile spec."
                    )
                compiler_flags = val.split(" ")
            elif key == ArmCompileSpec._OUTPUT_FORMAT_KEY:
                if output_format is not None:
                    raise ValueError(
                        "More than one output format entry in compile spec."
                    )
                output_format = val
            elif key == ArmCompileSpec._DEBUG_ARTIFACT_KEY:
                if path_for_intermediates is not None:
                    raise ValueError(
                        "More than one debug artifact path entry in compile spec."
                    )
                path_for_intermediates = val
            elif key == ArmCompileSpec._LEGACY_DEBUG_MODE_KEY:
                if tosa_debug_mode is not None:
                    raise ValueError(
                        "More than one tosa_debug_mode entry in compile spec."
                    )
                tosa_debug_mode = cls.DebugMode[val]
            elif key == ArmCompileSpec._DEBUG_MODES_KEY:
                if debug_modes is not None:
                    raise ValueError("More than one debug_modes entry in compile spec.")
                debug_modes = [cls.DebugMode[name] for name in val.split(",")]
            elif key == ArmCompileSpec._TRANSFORM_PIPELINE_CONFIG_KEY:
                if pipeline_config is not None:
                    raise ValueError(
                        "More than one transform pipeline entry in compile spec."
                    )
                pipeline_config = ArmPassPipelineConfig.from_dict(json.loads(val))
            elif key == ArmCompileSpec._PRESERVE_IO_QUANT_KEY:
                preserve_io_quantization = str(val).lower() in ("1", "true", "yes")
            elif key == ArmCompileSpec._TOSA_DEV_MODE:
                if tosa_dev_mode is not None:
                    raise ValueError(
                        "More than one tosa_sw_dev_mode entry in compile spec."
                    )
                tosa_dev_mode = str(val).lower() in ("1", "true", "yes")
            else:
                unknown_specs[key] = val

        if tosa_spec is None:
            raise ValueError("No tosa_spec in compile spec.")
        if output_format is None:
            raise ValueError("No output_format in compile spec.")
        if output_format != cls._get_output_format():
            raise ValueError(
                f"Incorrect output format '{output_format}' for {cls.__name__}, expected '{cls._get_output_format()}'"
            )
        if compiler_flags is None:
            compiler_flags = []

        # Create new object from class, but bypass __init__ and use _set_compile_specs instead.
        compile_spec = cls.__new__(cls)
        compile_spec._set_compile_specs(
            tosa_spec=tosa_spec,
            compiler_flags=compiler_flags,
            path_for_intermediates=path_for_intermediates,
            pipeline_config=pipeline_config,
            preserve_io_quantization=preserve_io_quantization,
            tosa_dev_mode=tosa_dev_mode,
        )
        if debug_modes is None:
            debug_modes = []
        if tosa_debug_mode is not None:
            debug_modes.append(tosa_debug_mode)
        compile_spec.dump_debug_info(debug_modes)
        cls._from_list_hook(compile_spec, unknown_specs)
        compile_spec._validate()
        return compile_spec

    @classmethod
    def _from_list_hook(cls, compile_spec, specs: dict[str, str]):  # noqa: B027
        """Allows subclasses to hook into parsing compile spec lists."""
        pass

    @abstractmethod
    def _validate(self):
        """Throws an error if the compile spec is not valid."""

    def _to_list(self):
        """Get the ArmCompileSpec in list form."""
        if not self.tosa_spec:
            raise ValueError("tosa_spec must be set before calling _to_list()")

        # Always supply a TOSA version
        compile_spec = [
            CompileSpec(ArmCompileSpec._TOSA_SPEC_KEY, str(self.tosa_spec).encode())
        ]

        # Add compile flags, these are backend specific, refer to the backend
        # documentation.
        if len(self.compiler_flags) > 0:
            compile_spec += [
                CompileSpec(
                    ArmCompileSpec._COMPILE_FLAGS_KEY,
                    " ".join(self.compiler_flags).encode(),
                ),
            ]

        # Add output format to identify kind of compile spec.
        compile_spec.append(
            CompileSpec(
                ArmCompileSpec._OUTPUT_FORMAT_KEY, self._get_output_format().encode()
            )
        )

        if self.path_for_intermediates is not None:
            compile_spec.append(
                CompileSpec(
                    ArmCompileSpec._DEBUG_ARTIFACT_KEY,
                    self.path_for_intermediates.encode(),
                )
            )

        if self.debug_modes and not self.path_for_intermediates:
            raise ValueError(
                "dump_debug_info() must be used in conjunction with dump_intermediate_artifacts_to()"
            )

        tosa_debug_mode = self.tosa_debug_mode
        if tosa_debug_mode is not None:
            compile_spec.append(
                CompileSpec(
                    ArmCompileSpec._LEGACY_DEBUG_MODE_KEY, tosa_debug_mode.name.encode()
                )
            )

        if self.debug_modes:
            compile_spec.append(
                CompileSpec(
                    ArmCompileSpec._DEBUG_MODES_KEY,
                    ",".join(
                        mode.name for mode in self.DebugMode if mode in self.debug_modes
                    ).encode(),
                )
            )

        if self._pipeline_config is not None and not self._pipeline_config.is_default():
            compile_spec.append(
                CompileSpec(
                    ArmCompileSpec._TRANSFORM_PIPELINE_CONFIG_KEY,
                    self._pipeline_config.serialize(),
                )
            )
        compile_spec.append(
            CompileSpec(
                ArmCompileSpec._PRESERVE_IO_QUANT_KEY,
                str(bool(self.preserve_io_quantization)).encode(),
            )
        )

        if self.tosa_dev_mode is not None:
            compile_spec.append(
                CompileSpec(
                    ArmCompileSpec._TOSA_DEV_MODE,
                    str(bool(self.tosa_dev_mode)).encode(),
                )
            )

        return compile_spec

    def _set_preserve_io_quantization(self, enabled: bool) -> "ArmCompileSpec":
        """Preserve Q/DQ nodes at IO boundaries when lowering."""
        self.preserve_io_quantization = enabled
        self._warn_if_redundant_preserve_io_quantization()
        return self

    def _warn_if_redundant_preserve_io_quantization(self) -> None:
        """Warn when preserve_io_quantization has no effect.

        INT-only specs already preserve IO quantization naturally.

        """
        if (
            self.preserve_io_quantization
            and self.tosa_spec.support_integer()
            and not self.tosa_spec.support_float()
        ):
            warnings.warn(
                "preserve_io_quantization=True is redundant for INT-only TOSA "
                "specifications because boundary Q/DQ are already de-tagged.",
                stacklevel=3,
            )

    def _get_pass_pipeline_config(self) -> ArmPassPipelineConfig:
        """Return the configuration for the Arm pass pipeline.

        Subclasses may override to tweak defaults for specific targets.

        """
        if self._pipeline_config is None:
            self._pipeline_config = self._create_default_pipeline_config()
        return self._pipeline_config

    def set_pass_pipeline_config(self, config: ArmPassPipelineConfig) -> None:
        """Set the configuration for the Arm pass pipeline.

        Args:
            config: The custom ArmPassPipelineConfig to set.

        """
        self._pipeline_config = config

    def _create_default_pipeline_config(self) -> ArmPassPipelineConfig:
        config = ArmPassPipelineConfig()
        if self.tosa_spec.is_U55_subset:
            # Keep U55 on STABLE instead of the generic MASKED default:
            # MASKED also enables masked_fill decomposition, which lowers to
            # where/full_like and is not a good default fit for U55.
            config.softmax = SoftmaxDecompositionConfig.STABLE
        return config

    def _get_intermediate_path(self) -> str | None:
        """Get the path used for dumping intermediate results.

        Returns:
            Path where TOSA and PTE intermediate results are saved.

        """
        return self.path_for_intermediates

    def dump_intermediate_artifacts_to(self, output_path: str | None):
        """Set a path for dumping TOSA and PTE intermediate results.

        Args:
            output_path: Path to dump intermediate results to.

        """
        self.path_for_intermediates = output_path
        return self

    @property
    def tosa_debug_mode(self) -> DebugMode | None:
        """Return the selected TOSA artifact format."""
        tosa_modes = self.debug_modes & {self.DebugMode.JSON, self.DebugMode.TOSA}
        return next(iter(tosa_modes), None)

    @tosa_debug_mode.setter
    def tosa_debug_mode(self, debug_mode: DebugMode | None) -> None:
        self.debug_modes = self.debug_modes - {self.DebugMode.JSON, self.DebugMode.TOSA}
        if debug_mode is not None:
            self.debug_modes |= {debug_mode}

    def dump_debug_info(self, debug_mode: DebugMode | list[DebugMode] | None):
        """Dump debugging information into the intermediates path.

        Args:
            debug_mode (DebugMode | list[DebugMode] | None): The debug mode
                or modes to use for dumping debug information.

        """
        if debug_mode is None:
            selected_modes: list[ArmCompileSpec.DebugMode] = []
        else:
            selected_modes = (
                debug_mode if isinstance(debug_mode, list) else [debug_mode]
            )
        if not all(isinstance(mode, self.DebugMode) for mode in selected_modes):
            raise TypeError("Expected DebugMode values.")
        modes = frozenset(selected_modes)
        tosa_modes = modes & {self.DebugMode.JSON, self.DebugMode.TOSA}
        if len(tosa_modes) > 1:
            raise ValueError("Select either JSON or TOSA debug output.")
        self.debug_modes = modes
        return self

    def _set_tosa_dev_mode(self, tosa_dev_mode: bool):
        """Sets whether to enable TOSA software development mode.

        Args:
            tosa_dev_mode: Boolean indicating whether to enable TOSA software development mode.

        """
        self.tosa_dev_mode = tosa_dev_mode
        return self

    @classmethod
    @abstractmethod
    def _get_output_format(cls) -> str:
        """Returns a constant string that is the output format of the class."""
