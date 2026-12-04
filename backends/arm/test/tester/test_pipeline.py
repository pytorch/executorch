# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import logging
import os
import tempfile
import warnings as _warnings
from pathlib import Path

from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import executorch.backends.arm.test.tester.arm_tester as arm_tester_module

import torch
import tosa_serializer as ts
from executorch.backends.arm.common.arm_compile_spec import ArmCompileSpec
from executorch.backends.arm.ethosu import EthosUCompileSpec

from executorch.backends.arm.quantizer import (
    EthosUQuantizer,
    get_symmetric_a16w8_quantization_config,
    get_symmetric_quantization_config,
    TOSAQuantizer,
    VgfQuantizer,
)
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.analyze_output_utils import (
    compare_rel_frobenius_and_cosine_similarity,
)
from executorch.backends.arm.test.tester.arm_tester import ArmTester, RunPasses
from executorch.backends.arm.test.tester.pte_diff_utils import (
    _read_tosa_ops,
    format_tosa_delegate_diff,
    pte_diff_within_tolerance,
    tosa_delegate_op_names_equal,
    tosa_delegate_payloads_equal,
)
from executorch.backends.arm.test.tester.quantize import ArmQuantize as Quantize
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)

from executorch.backends.arm.util._factory import create_quantizer
from executorch.backends.arm.vgf.compile_spec import VgfCompileSpec
from executorch.backends.test.harness.stages import StageType
from executorch.devtools.pte_tool.diff_pte import (
    diff_pte as _diff_pte,
    format_diff_result,
    PTEDiffResult,
)
from executorch.exir.pass_base import ExportPass
from executorch.exir.pass_manager import PassType
from torch.export.graph_signature import InputKind, OutputKind
from torchao.quantization.pt2e.quantizer import QuantizationSpec
from tosa.TosaGraph import TosaGraph  # type: ignore[import-untyped]

DType = ts.DType
logger = logging.getLogger(__name__)
T = TypeVar("T", bound=Tuple[Any, ...])
"""Generic type used for test data in the pipeline.

Depends on which type the operator expects.

"""


def _has_quantizable_inputs(test_data: T) -> bool:
    for data in test_data:
        if isinstance(data, torch.Tensor) and data.is_floating_point():
            return True
    return False


class PipelineStage:
    """Container for a pipeline stage (callable plus arguments)."""

    def __init__(self, func: Callable, id: str, *args, **kwargs):
        self.id: str = id
        self.func: Callable = func
        self.args = args
        self.kwargs = kwargs
        self.is_called = False

    def __call__(self):
        if not self.is_called:
            self.func(*self.args, **self.kwargs)
        else:
            raise RuntimeError(f"{self.id} called twice.")
        self.is_called = True

    def update(self, *args, **kwargs):
        if not self.is_called:
            self.args = args
            self.kwargs = kwargs
        else:
            raise RuntimeError(f"{self.id} args updated after being called.")


class BasePipeline(Generic[T]):
    """The BasePipeline defines a list of stages to be applied to a
    torch.nn.module for lowering it in the Arm backend. To be inherited and
    adjusted for particular targets. Importantly, the pipeline list can be
    modified before running the pipeline to support various pipeline extensions
    and debugging usecases.

    Attributes:
        module: The module which the pipeline is applied to.
        test_data: Data used for quantizing and testing the module.
        aten_ops: Aten dialect ops expected to be found in the graph after export.
        compile_spec: The compile spec used in the lowering process.
        exir_ops: Exir dialect ops expected to be found in the graph after to_edge if not using
                  use_edge_to_transform_and_lower.
        use_edge_to_transform_and_lower: Selects betweeen two possible routes for lowering:
                tester.to_edge_transform_and_lower()
            or
                tester.to_edge().check(exir_ops).partition()

    """

    @staticmethod
    def _normalize_ops(ops: str | Sequence[str] | None) -> list[str]:
        if ops is None:
            return []
        if isinstance(ops, str):
            return [ops]
        return list(ops)

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        aten_ops: str | Sequence[str] | None,
        compile_spec: ArmCompileSpec,
        exir_ops: str | Sequence[str] | None = None,
        use_to_edge_transform_and_lower: bool = True,
        dynamic_shapes: Optional[Tuple[Any]] = None,
        transform_passes: Optional[
            Union[Sequence[PassType], Dict[str, Sequence[PassType]]]
        ] = None,
    ):
        self.tester = ArmTester(
            module,
            example_inputs=test_data,
            compile_spec=compile_spec,
            dynamic_shapes=dynamic_shapes,
            transform_passes=transform_passes,
        )

        self.aten_ops = self._normalize_ops(aten_ops)
        self.exir_ops = self._normalize_ops(exir_ops)
        self.test_data = test_data
        self._stages: list[PipelineStage] = []

        self.add_stage(self.tester.export)
        self.add_stage(self.tester.check, self.aten_ops, suffix="aten")
        if use_to_edge_transform_and_lower:
            self.add_stage(self.tester.to_edge_transform_and_lower)
        else:
            self.add_stage(self.tester.to_edge)
            self.add_stage(self.tester.check, self.exir_ops, suffix="exir")
            self.add_stage(self.tester.partition)
        self.add_stage(self.tester.check_not, self.exir_ops, suffix="exir")
        self.add_stage(
            self.tester.check_count,
            {"torch.ops.higher_order.executorch_call_delegate": 1},
            suffix="exir",
        )
        self.add_stage(self.tester.to_executorch)

    def add_stage(self, func: Callable, *args, **kwargs):
        """Adds a stage defined by a function with args and kwargs. By default
        appends to the pipeline. For stages which may be added multiple times to
        a pipeline, s.a. checks and debug stages, a suffix is appended with a
        dot to make sure every id is unique, e.g. check becomes check.0.

        Special kwargs:
            pos : specifies position in pipeline to add stage at.
            suffix : specifies a custom suffix to identify non unique stages, instead of a number.

        """
        pipeline_length = len(self._stages)

        pos = -1
        if "pos" in kwargs:
            pos = kwargs.pop("pos")

        if pos < 0:
            pos = pipeline_length + (pos + 1)
        if not -pipeline_length <= pos <= pipeline_length:
            raise ValueError(
                f"Pos must be between [-{pipeline_length}, {pipeline_length}]"
            )

        stage_id = func.__name__
        suffix = None
        if "suffix" in kwargs:
            suffix = kwargs.pop("suffix")
            if stage_id == "dump_artifact":
                args = (*args, suffix)

        unique_stages = [
            "quantize",
            "export",
            "to_edge_transform_and_lower",
            "to_edge",
            "partition",
            "to_executorch",
            "serialize",
        ]
        id_list = [stage.id for stage in self._stages]
        if stage_id in unique_stages:
            if stage_id in id_list:
                raise RuntimeError(f"Tried adding {stage_id} to pipeline twice.")
        else:
            if suffix is None:
                stages_containing_stage_id = [
                    id for id in id_list if stage_id == id.split(".")[0]
                ]

                suffix = str(len(stages_containing_stage_id))

            if not suffix == "0":
                stage_id = stage_id + "." + suffix

                if stage_id in id_list:
                    raise ValueError("Suffix must be unique in pipeline")

        pipeline_stage = PipelineStage(func, stage_id, *args, **kwargs)
        self._stages.insert(pos, pipeline_stage)

        logger.debug(f"Added stage {stage_id} to {type(self).__name__}")

        return self

    @property
    def quantizer(self) -> TOSAQuantizer:
        quantize_pipeline_stage = self._stages[self.find_pos("quantize")]
        quantize_stage = quantize_pipeline_stage.args[0]
        if isinstance(quantize_stage, Quantize):
            quantizer = quantize_stage.quantizer
            if isinstance(quantizer, TOSAQuantizer):
                return quantizer
            else:
                raise RuntimeError(
                    f"Quantizer in pipeline was {type(quantizer).__name__}, not TOSAQuantizer as expected."
                )
        else:
            raise RuntimeError(
                f"First argument of quantize stage was {type(quantize_stage).__name__}, not Quantize as expected."
            )

    def set_quantization_calibration(
        self,
        calibration_samples: Iterable[Any],
        dynamic_shapes: Optional[Tuple[Any, ...]] = None,
    ):
        """Calibrates the quantize stage with the given samples instead of the
        test data.
        """
        quantize_stage = self._stages[self.find_pos("quantize")].args[0]
        quantize_stage.calibration_samples = calibration_samples
        if dynamic_shapes is not None:
            quantize_stage.dynamic_shapes = dynamic_shapes
        return self

    def pop_stage(self, identifier: int | str):
        """Removes and returns the stage at postion pos."""
        if isinstance(identifier, int):
            stage = self._stages.pop(identifier)
        elif isinstance(identifier, str):
            pos = self.find_pos(identifier)
            stage = self._stages.pop(pos)
        else:
            raise TypeError("identifier must be an int or str")

        logger.debug(f"Removed stage {stage.id} from {type(self).__name__}")

        return stage

    def find_pos(self, stage_id: str):
        """Returns the position of the stage id."""
        for i, stage in enumerate(self._stages):
            if stage.id == stage_id:
                return i

        raise Exception(f"Stage id {stage_id} not found in pipeline")

    def has_stage(self, stage_id: str):
        try:
            return self.find_pos(stage_id) >= 0
        except:
            return False

    def add_stage_after(self, stage_id: str, func: Callable, *args, **kwargs):
        """Adds a stage after the given stage id."""
        pos = self.find_pos(stage_id) + 1
        kwargs["pos"] = pos

        self.add_stage(func, *args, **kwargs)
        return self

    def dump_artifact(self, stage_id: str, suffix: str | None = None):
        """Adds a dump_artifact stage after the given stage id."""
        self.add_stage_after(stage_id, self.tester.dump_artifact, suffix=suffix)
        return self

    def dump_operator_distribution(
        self, stage_id: str, suffix: str | None = None, include_dtypes: bool = False
    ):
        """Adds a dump_operator_distribution stage after the given stage id."""
        self.add_stage_after(
            stage_id,
            self.tester.dump_operator_distribution,
            suffix=suffix,
            include_dtypes=include_dtypes,
        )
        return self

    def visualize(self, stage_id: str, suffix: str | None = None):
        """Adds a dump_operator_distribution stage after the given stage id."""
        self.add_stage_after(stage_id, self.tester.visualize, suffix=suffix)
        return self

    def _compare_pte(
        self,
        pte: bytes | str | os.PathLike[str],
        verbose: bool = False,
        max_samples: int = 10,
        atol: float = 0.0,
        rtol: float = 0.0,
        allow_tosa_op_name_only_match: bool = False,
    ):
        """Compare the to_executorch PTE with another PTE."""
        reference_pte = self.tester.get_artifact(StageType.TO_EXECUTORCH).buffer

        if isinstance(pte, bytes):
            pte_data = pte
            pte_path = "generated.pte"
        else:
            pte_path = os.fspath(pte)
            with open(pte_path, "rb") as pte_file:
                pte_data = pte_file.read()

        result = _diff_pte(
            reference_pte,
            pte_data,
            "to_executorch.pte",
            pte_path,
            max_samples=max_samples,
        )
        if not result.bitwise_equal and not self._pte_diff_within_tolerance(
            result,
            reference_pte,
            pte_data,
            atol,
            rtol,
            allow_tosa_op_name_only_match,
        ):
            message = format_diff_result(result, verbose=verbose)
            extra_diff = self._format_extra_pte_diff(
                reference_pte, pte_data, max_samples=max_samples
            )
            if extra_diff:
                message = message + "\n" + "\n".join(extra_diff)
            print(message)
            raise AssertionError(message)

    def _format_extra_pte_diff(
        self,
        data_a: bytes,
        data_b: bytes,
        max_samples: int,
    ) -> list[str]:
        return []

    def _pte_diff_within_tolerance(
        self,
        result: PTEDiffResult,
        data_a: bytes,
        data_b: bytes,
        atol: float,
        rtol: float,
        allow_tosa_op_name_only_match: bool = False,
    ) -> bool:
        return pte_diff_within_tolerance(result, data_a, data_b, atol=atol, rtol=rtol)

    def diff_pte(
        self,
        pte: bytes | str | os.PathLike[str],
        verbose: bool = False,
        max_samples: int = 10,
        atol: float = 0.0,
        rtol: float = 0.0,
        allow_tosa_op_name_only_match: bool = False,
    ):
        """Add a stage to compare the to_executorch PTE with another PTE.

        Set allow_tosa_op_name_only_match to accept changed TOSA delegate
        payload bytes when their decoded operator-name sequences match.

        """
        self.add_stage_after(
            "to_executorch",
            self._compare_pte,
            pte,
            verbose=verbose,
            max_samples=max_samples,
            atol=atol,
            rtol=rtol,
            allow_tosa_op_name_only_match=allow_tosa_op_name_only_match,
            suffix="diff_pte",
        )
        return self

    def count_tosa_ops(self, expected_ops: Dict[str, int]):
        """Assert the number of TOSA ops in the graph,"""
        if not self.has_stage("to_edge_transform_and_lower"):
            raise RuntimeError(
                "count_tosa_ops requires to_edge_transform_and_lower in the pipeline."
            )

        def _count_tosa_ops():
            stage = self.tester.stages[StageType.TO_EDGE_TRANSFORM_AND_LOWER]
            graph_module = stage.graph_module
            arm_tester_module.count_tosa_ops(graph_module, expected_ops)

        self.add_stage_after(
            "to_edge_transform_and_lower",
            _count_tosa_ops,
            suffix="tosa_ops",
        )
        return self

    def count_program_io_kinds(
        self,
        expected_inputs: dict[InputKind, int] | None,
        expected_outputs: dict[OutputKind, int] | None,
    ):
        """Assert the count of inputs/output specs of the ExportedProgram is
        correct.
        """
        if not self.has_stage("to_edge_transform_and_lower"):
            raise RuntimeError(
                "count_program_io requires to_edge_transform_and_lower in the pipeline."
            )

        def _count_program_io_kinds():
            stage = self.tester.get_artifact(StageType.TO_EDGE_TRANSFORM_AND_LOWER)
            arm_tester_module.count_program_io_kinds(
                stage.exported_program(), expected_inputs, expected_outputs
            )

        self.add_stage_after(
            "to_edge_transform_and_lower", _count_program_io_kinds, suffix="count_io"
        )
        return self

    def change_args(self, stage_id: str, *args, **kwargs):
        """Updates the args to the given stage id."""
        pos = self.find_pos(stage_id)
        pipeline_stage = self._stages[pos]
        pipeline_stage.update(*args, **kwargs)
        return self

    def run_and_compare_to_initial_model(
        self,
        frobenius_threshold: float | None = 0.01,
        cosine_threshold: float | None = 0.99,
        clean_reference: bool = True,
        compared_stage="export",
    ):
        self.add_stage_after(
            compared_stage,
            self.tester.run_method_and_compare_outputs,
            inputs=self.test_data,
            atol=0,  # Not used
            rtol=0,
            qtol=0,
            reference_stage_type=StageType.INITIAL_MODEL,
            run_eager_mode=True,
            compare_callback=lambda ref, test, qparam: compare_rel_frobenius_and_cosine_similarity(
                ref,
                test,
                qparam,
                frobenius_threshold,
                cosine_threshold,
                clean_reference,
            ),
            suffix="original_model",
        )

    def run(self):
        """Calls each stage in order."""
        stage_list = [stage.id for stage in self._stages]
        logger.info(f"Running pipeline with stages:\n {stage_list}.")

        for stage in self._stages:
            try:
                stage()
            except Exception as e:
                logger.error(f"\nFailure in stage <{stage.id}>: \n   {str(e)}")
                raise e


class TOSAPipeline(BasePipeline, Generic[T]):
    @staticmethod
    def is_tosa_ref_model_available():
        """Checks if the TOSA reference model is available."""
        # Not all deployments of ET have the TOSA reference model available.
        # Make sure we don't try to use it if it's not available.
        try:
            import tosa_reference_model  # type: ignore[import-untyped]

            # Check if the module has content
            return bool(dir(tosa_reference_model))
        except ImportError:
            return False

    def _format_extra_pte_diff(
        self,
        data_a: bytes,
        data_b: bytes,
        max_samples: int,
    ) -> list[str]:
        return format_tosa_delegate_diff(
            data_a,
            data_b,
            max_samples=max_samples,
            read_tosa_ops=_read_tosa_ops,
        )

    def _pte_diff_within_tolerance(
        self,
        result: PTEDiffResult,
        data_a: bytes,
        data_b: bytes,
        atol: float,
        rtol: float,
        allow_tosa_op_name_only_match: bool = False,
    ) -> bool:
        if super()._pte_diff_within_tolerance(
            result, data_a, data_b, atol, rtol, allow_tosa_op_name_only_match
        ):
            return True
        if tosa_delegate_payloads_equal(data_a, data_b):
            return True
        if not allow_tosa_op_name_only_match:
            return False
        return tosa_delegate_op_names_equal(
            data_a, data_b, read_tosa_ops=_read_tosa_ops
        )

    def run(self):
        if (
            self.has_stage("run_method_and_compare_outputs")
            and not self.is_tosa_ref_model_available()
        ):
            _warnings.warn(
                "Warning: Skipping run_method_and_compare_outputs stage. TOSA reference model is not available."
            )
            self.pop_stage("run_method_and_compare_outputs")
        super().run()


class TosaPipelineINT(TOSAPipeline, Generic[T]):
    """Lowers a graph to INT TOSA spec (with quantization) and tests it with the
    TOSA reference model.

    Attributes:
       module: The module which the pipeline is applied to.
       test_data: Data used for quantizing and testing the module.

       aten_op: Aten dialect ops expected to be found in the graph after export.
       exir_op: Exir dialect ops expected to be found in the graph after to_edge.
       if not using use_to_edge_transform_and_lower.

       run_on_tosa_ref_model: Set to true to test the tosa file on the TOSA reference model.
       symmetric_io_quantization: Whether to use symmetric I/O quantization.
       per_channel_quantization: Whether to use per-channel quantization.
       is_qat: Whether to prepare the model for quantization-aware training instead of PTQ.
       use_to_edge_transform_and_lower: Selects betweeen two possible ways of lowering the module.
       custom_path : Path to dump intermediate artifacts such as tosa and pte to.
       tosa_debug_mode: Optional debug mode for TOSA compilation.
       atol: Absolute tolerance for output comparison.
       rtol: Relative tolerance for output comparison.
       qtol: Quantization tolerance for output comparison.
       compare_tosa_ref_model_outputs: Whether to compare TOSA reference model
               outputs against the eager or quantized reference outputs.
       frobenius_threshold: Threshold for Frobenius norm comparison with original model
       cosine_threshold: Threshold for cosine similarity comparison with original model
       dynamic_shapes: Optional dynamic shape specifications.
       tosa_version: TOSA version string to target.
       tosa_extensions: Optional list of TOSA extensions.
       epsilon: Epsilon used in quantization configuration.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        aten_op: str | List[str],
        exir_op: Optional[str | List[str]] = None,
        run_on_tosa_ref_model: bool = True,
        symmetric_io_quantization: bool = False,
        per_channel_quantization: bool = True,
        use_to_edge_transform_and_lower: bool = True,
        custom_path: str | None = None,
        tosa_debug_mode: Optional[ArmCompileSpec.DebugMode] = None,
        atol: float = 1e-03,
        rtol: float = 1e-03,
        qtol: int = 1,
        compare_tosa_ref_model_outputs: bool = True,
        frobenius_threshold: float | None = 0.15,
        cosine_threshold: float | None = 0.9,
        dynamic_shapes: Optional[Tuple[Any]] = None,
        tosa_version: Optional[str] = "1.0",
        tosa_extensions: Optional[List[str]] = None,
        epsilon: float = 2**-16,
        fold_quantize: bool = True,
        is_qat: bool = False,
    ):
        if tosa_extensions is None:
            tosa_extensions = []
        tosa_spec_str = f"TOSA-{tosa_version}+INT" + "".join(
            [f"+{ext}" for ext in tosa_extensions]
        )
        tosa_spec = TosaSpecification.create_from_string(tosa_spec_str)

        compile_spec = common.get_tosa_compile_spec(
            tosa_spec,
            custom_path=custom_path,
            tosa_debug_mode=tosa_debug_mode,
        )
        quantizer = TOSAQuantizer(compile_spec)
        # choose 16A8W quantization config when int16 extension is requested
        if "int16" in tosa_extensions:
            quantization_config = get_symmetric_a16w8_quantization_config(
                is_per_channel=per_channel_quantization,
                is_qat=is_qat,
                epsilon=epsilon,
            )
        else:
            quantization_config = get_symmetric_quantization_config(
                is_per_channel=per_channel_quantization,
                is_qat=is_qat,
            )
        if symmetric_io_quantization:
            quantizer.set_io(quantization_config)
        quant_stage = Quantize(
            quantizer,
            quantization_config,
            is_qat=is_qat,
            fold_quantize=fold_quantize,
        )

        super().__init__(
            module,
            test_data,
            aten_op,
            compile_spec,
            exir_op,
            use_to_edge_transform_and_lower,
            dynamic_shapes,
        )
        self.add_stage(self.tester.quantize, quant_stage, pos=0)

        remove_torch_quant_nodes_stage = (
            "to_edge_transform_and_lower"
            if use_to_edge_transform_and_lower
            else "partition"
        )

        if _has_quantizable_inputs(test_data):
            # only add stages if we have quantizable input
            self.add_stage_after(
                "quantize",
                self.tester.check,
                [
                    "torch.ops.quantized_decomposed.dequantize_per_tensor.default",
                    "torch.ops.quantized_decomposed.quantize_per_tensor.default",
                ],
                suffix="quant_nodes",
            )
            self.add_stage_after(
                remove_torch_quant_nodes_stage,
                self.tester.check_not,
                [
                    "torch.ops.quantized_decomposed.dequantize_per_tensor.default",
                    "torch.ops.quantized_decomposed.quantize_per_tensor.default",
                ],
                suffix="quant_nodes",
            )

        # For pure INT lowering, outer exir Q/DQ nodes remain in the graph because we can't partition them.
        # In INT+FP lowering, we partition these nodes, so a check is added to verify that.
        if tosa_spec.support_integer() and tosa_spec.support_float():
            self.add_stage_after(
                remove_torch_quant_nodes_stage,
                self.tester.check_not,
                [
                    "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default",
                    "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default",
                    "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_channel_default",
                    "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_channel_default",
                ],
                suffix="exir_quant_nodes",
            )

        if run_on_tosa_ref_model:
            self.add_stage(
                self.tester.run_method_and_compare_outputs,
                atol=atol,
                rtol=rtol,
                qtol=qtol,
                inputs=self.test_data,
                compare_outputs=compare_tosa_ref_model_outputs,
            )

        self.run_and_compare_to_initial_model(
            frobenius_threshold=frobenius_threshold,
            cosine_threshold=cosine_threshold,
            clean_reference=True,
        )


class TosaPipelineFP(TOSAPipeline, Generic[T]):
    """Lowers a graph to FP TOSA spec and tests it with the TOSA reference
    model.

    Attributes:
       module: The module which the pipeline is applied to.
       test_data: Data used for quantizing and testing the module.

       aten_ops: Aten dialect ops expected to be found in the graph after export.
       exir_ops: Exir dialect ops expected to be found in the graph after to_edge.
       if not using use_edge_to_transform_and_lower.

       run_on_tosa_ref_model: Set to true to test the tosa file on the TOSA reference model.
       compare_tosa_ref_model_outputs: Whether to compare TOSA reference model
               outputs against eager reference outputs.

       tosa_version: A string for identifying the TOSA version, see common.get_tosa_compile_spec for
                     options.
       use_edge_to_transform_and_lower: Selects betweeen two possible ways of lowering the module.
       custom_path : Path to dump intermediate artifacts such as tosa and pte to.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        aten_op: str | List[str],
        exir_op: Optional[str | List[str]] = None,
        run_on_tosa_ref_model: bool = True,
        use_to_edge_transform_and_lower: bool = True,
        custom_path: str | None = None,
        tosa_debug_mode: Optional[ArmCompileSpec.DebugMode] = None,
        atol: float = 1e-03,
        rtol: float = 1e-03,
        qtol: int = 0,
        compare_tosa_ref_model_outputs: bool = True,
        dynamic_shapes: Optional[Tuple[Any]] = None,
        transform_passes: Optional[
            Union[Sequence[PassType], Dict[str, Sequence[PassType]]]
        ] = None,
        tosa_version: Optional[str] = "1.0",
        tosa_extensions: Optional[List[str]] = None,
    ):
        if tosa_extensions is None:
            tosa_extensions = []
        tosa_specification = f"TOSA-{tosa_version}+FP" + "".join(
            [f"+{ext}" for ext in tosa_extensions]
        )

        compile_spec = common.get_tosa_compile_spec(
            tosa_specification,
            custom_path=custom_path,
            tosa_debug_mode=tosa_debug_mode,
        )
        super().__init__(
            module,
            test_data,
            aten_op,
            compile_spec,
            exir_op,
            use_to_edge_transform_and_lower,
            dynamic_shapes=dynamic_shapes,
            transform_passes=transform_passes,
        )
        self.add_stage_after(
            "export",
            self.tester.check_not,
            [
                "torch.ops.quantized_decomposed.dequantize_per_tensor.default",
                "torch.ops.quantized_decomposed.quantize_per_tensor.default",
            ],
            suffix="quant_nodes",
        )

        if run_on_tosa_ref_model:
            self.add_stage(
                self.tester.run_method_and_compare_outputs,
                atol=atol,
                rtol=rtol,
                qtol=qtol,
                inputs=self.test_data,
                compare_outputs=compare_tosa_ref_model_outputs,
            )


class EthosUPipelineINTBase(BasePipeline, Generic[T]):
    """Base class that encapsulates shared Ethos-U INT pipeline setup."""

    def __init__(
        self,
        compile_spec: EthosUCompileSpec,
        module: torch.nn.Module,
        test_data: T,
        aten_ops: str | List[str],
        exir_ops: str | Sequence[str] | None,
        run_on_fvp: bool = True,
        symmetric_io_quantization: bool = False,
        per_channel_quantization: bool = True,
        a16w8_quantization: bool = False,
        use_to_edge_transform_and_lower: bool = True,
        atol: float = 1e-03,
        rtol: float = 1e-03,
        qtol: int = 1,
        epsilon: float = 2**-12,
        fold_quantize: bool = True,
    ):
        super().__init__(
            module,
            test_data,
            aten_ops,
            compile_spec,
            exir_ops,
            use_to_edge_transform_and_lower,
        )

        quantizer = EthosUQuantizer(compile_spec)
        # choose int8 or int16 activation quantization
        if a16w8_quantization:
            quantization_config = get_symmetric_a16w8_quantization_config(
                is_per_channel=per_channel_quantization, epsilon=epsilon
            )
        else:
            quantization_config = get_symmetric_quantization_config(
                is_per_channel=per_channel_quantization
            )
        if symmetric_io_quantization:
            quantizer.set_io(quantization_config)
        quant_stage = Quantize(
            quantizer, quantization_config, fold_quantize=fold_quantize
        )

        self.add_stage(self.tester.quantize, quant_stage, pos=0)

        remove_quant_nodes_stage = (
            "to_edge_transform_and_lower"
            if use_to_edge_transform_and_lower
            else "partition"
        )

        if _has_quantizable_inputs(test_data):
            # only add stages if we have quantizable input
            self.add_stage_after(
                "quantize",
                self.tester.check,
                [
                    "torch.ops.quantized_decomposed.dequantize_per_tensor.default",
                    "torch.ops.quantized_decomposed.quantize_per_tensor.default",
                ],
                suffix="quant_nodes",
            )
            self.add_stage_after(
                remove_quant_nodes_stage,
                self.tester.check_not,
                [
                    "torch.ops.quantized_decomposed.dequantize_per_tensor.default",
                    "torch.ops.quantized_decomposed.quantize_per_tensor.default",
                ],
                suffix="quant_nodes",
            )

        if run_on_fvp:
            self.add_stage(self.tester.serialize)
            self.add_stage(
                self.tester.run_method_and_compare_outputs,
                atol=atol,
                rtol=rtol,
                qtol=qtol,
                inputs=self.test_data,
            )

    def expect_portable_ops(self, ops: Sequence[str], n_expected_delegates: int):
        """Check a mixed graph and execute it with the portable-kernel runner.

        Args:
            ops (Sequence[str]): Edge operators expected outside delegates.
            n_expected_delegates (int): Expected number of delegate calls.

        """
        self.tester.use_portable_ops = True
        if self.has_stage("check_not.exir"):
            self.change_args(
                "check_not.exir", [op for op in self.exir_ops if op not in ops]
            )
        self.change_args(
            "check_count.exir",
            {"torch.ops.higher_order.executorch_call_delegate": n_expected_delegates},
        )
        self.add_stage_after(
            "to_edge_transform_and_lower",
            self.tester.check,
            list(ops),
            suffix="portable",
        )
        # Portable operators retain quantize/dequantize boundaries.
        if self.has_stage("check_not.quant_nodes"):
            self.pop_stage("check_not.quant_nodes")


class EthosU55PipelineINT(EthosUPipelineINTBase, Generic[T]):
    """Lowers a graph to u55 INT TOSA spec and tests it on the Corstone300 FVP,
    if run_on_fvp is true.

    Attributes:
       module: The module which the pipeline is applied to.
       test_data: Data used for quantizing and testing the module.
       aten_ops: Aten dialect ops expected to be found in the graph after export.

       exir_ops: Exir dialect ops expected to be found in the graph after to_edge.
       if not using use_edge_to_transform_and_lower.
       run_on_fvp: Set to true to test the pte file on a fvp simulator.
       use_edge_to_transform_and_lower: Selects between two possible ways of lowering the module.
       custom_path : Path to dump intermediate artifacts such as tosa and pte to.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        aten_ops: str | List[str],
        exir_ops: str | Sequence[str] | None = None,
        run_on_fvp: bool = True,
        symmetric_io_quantization: bool = False,
        per_channel_quantization: bool = True,
        a16w8_quantization: bool = False,
        use_to_edge_transform_and_lower: bool = True,
        custom_path: str | None = None,
        tosa_debug_mode: Optional[ArmCompileSpec.DebugMode] = None,
        atol: float = 1e-03,
        rtol: float = 1e-03,
        qtol: int = 1,
        epsilon: float = 2**-12,
        fold_quantize: bool = True,
    ):
        compile_spec = common.get_u55_compile_spec(
            custom_path=custom_path,
            tosa_debug_mode=tosa_debug_mode,
        )
        super().__init__(
            compile_spec,
            module,
            test_data,
            aten_ops,
            exir_ops,
            run_on_fvp=run_on_fvp,
            symmetric_io_quantization=symmetric_io_quantization,
            per_channel_quantization=per_channel_quantization,
            a16w8_quantization=a16w8_quantization,
            use_to_edge_transform_and_lower=use_to_edge_transform_and_lower,
            atol=atol,
            rtol=rtol,
            qtol=qtol,
            epsilon=epsilon,
            fold_quantize=fold_quantize,
        )


class EthosU85PipelineINT(EthosUPipelineINTBase, Generic[T]):
    """Lowers a graph to u85 INT TOSA spec and tests it on the Corstone320 FVP,
    if run_on_fvp is true.

    Attributes:
       module: The module which the pipeline is applied to.
       test_data: Data used for quantizing and testing the module.
       aten_ops: Aten dialect ops expected to be found in the graph after export.

       exir_ops: Exir dialect ops expected to be found in the graph after to_edge if not using
                 use_edge_to_transform_and_lower.
       run_on_fvp: Set to true to test the pte file on a fvp simulator.
       use_edge_to_transform_and_lower: Selects between two possible ways of lowering the module.
       custom_path : Path to dump intermediate artifacts such as tosa and pte to.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        aten_ops: str | List[str],
        exir_ops: str | Sequence[str] | None = None,
        run_on_fvp: bool = True,
        symmetric_io_quantization: bool = False,
        per_channel_quantization: bool = True,
        a16w8_quantization: bool = False,
        use_to_edge_transform_and_lower: bool = True,
        custom_path: str | None = None,
        tosa_debug_mode: Optional[ArmCompileSpec.DebugMode] = None,
        atol: float = 1e-03,
        rtol: float = 1e-03,
        qtol: int = 1,
        epsilon: float = 2**-12,
        fold_quantize: bool = True,
    ):
        compile_spec = common.get_u85_compile_spec(
            custom_path=custom_path,
            tosa_debug_mode=tosa_debug_mode,
        )
        super().__init__(
            compile_spec,
            module,
            test_data,
            aten_ops,
            exir_ops,
            run_on_fvp=run_on_fvp,
            symmetric_io_quantization=symmetric_io_quantization,
            per_channel_quantization=per_channel_quantization,
            a16w8_quantization=a16w8_quantization,
            use_to_edge_transform_and_lower=use_to_edge_transform_and_lower,
            atol=atol,
            rtol=rtol,
            qtol=qtol,
            epsilon=epsilon,
            fold_quantize=fold_quantize,
        )


class EthosU65PipelineINT(EthosUPipelineINTBase, Generic[T]):
    """Lowers a graph to u65 INT TOSA spec and tests it on the Corstone300 U65
    FVP, if run_on_fvp is true.

    Attributes:
       module: The module which the pipeline is applied to.
       test_data: Data used for quantizing and testing the module.
       aten_ops: Aten dialect ops expected to be found in the graph after export.

       exir_ops: Exir dialect ops expected to be found in the graph after to_edge if not using
                 use_edge_to_transform_and_lower.
       run_on_fvp: Set to true to test the pte file on a fvp simulator.
       use_edge_to_transform_and_lower: Selects between two possible ways of lowering the module.
       custom_path : Path to dump intermediate artifacts such as tosa and pte to.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        aten_ops: str | List[str],
        exir_ops: str | Sequence[str] | None = None,
        run_on_fvp: bool = True,
        symmetric_io_quantization: bool = False,
        per_channel_quantization: bool = True,
        a16w8_quantization: bool = False,
        use_to_edge_transform_and_lower: bool = True,
        custom_path: str | None = None,
        tosa_debug_mode: Optional[ArmCompileSpec.DebugMode] = None,
        atol: float = 1e-03,
        rtol: float = 1e-03,
        qtol: int = 1,
        epsilon: float = 2**-12,
        fold_quantize: bool = True,
    ):
        compile_spec = common.get_u65_compile_spec(
            custom_path=custom_path,
            tosa_debug_mode=tosa_debug_mode,
        )
        super().__init__(
            compile_spec,
            module,
            test_data,
            aten_ops,
            exir_ops,
            run_on_fvp=run_on_fvp,
            symmetric_io_quantization=symmetric_io_quantization,
            per_channel_quantization=per_channel_quantization,
            a16w8_quantization=a16w8_quantization,
            use_to_edge_transform_and_lower=use_to_edge_transform_and_lower,
            atol=atol,
            rtol=rtol,
            qtol=qtol,
            epsilon=epsilon,
            fold_quantize=fold_quantize,
        )


class PassPipeline(TOSAPipeline, Generic[T]):
    """Runs single passes directly on an edge_program and checks operators
    before/after.

    Attributes:
        module: The module which the pipeline is applied to.
        test_data: Data used for quantizing and testing the module.
        tosa_version: The TOSA-version which to test for.

        ops_before_pass : Ops expected to be found in the graph before passes.
        ops_not_before_pass : Ops expected not to be found in the graph before passes.
        ops_after_pass : Ops expected to be found in the graph after passes.
        ops_notafter_pass : Ops expected not to be found in the graph after passes.

        pass_list: List of regular passes.
        pass_functions: List of functions applied directly to the exported program.
        passes_with_exported_program: List of passes initiated with an exported_program.
        custom_path : Path to dump intermediate artifacts such as tosa and pte to.

    Passes are run in order pass_list -> pass_functions -> passes_with_exported_program.
    See arm_tester.RunPasses() for more information.

    The pipeline tags nodes before running the passes and checks that every node
    in the resulting graph carries a tag.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        quantize: Optional[bool] = False,
        ops_before_pass: Optional[Dict[str, int]] = None,
        ops_not_before_pass: Optional[list[str]] = None,
        ops_after_pass: Optional[Dict[str, int]] = None,
        ops_not_after_pass: Optional[list[str]] = None,
        pass_list: Optional[List[Type[PassType]]] = None,
        pass_functions: Optional[List[Callable]] = None,
        passes_with_exported_program: Optional[List[Type[ExportPass]]] = None,
        custom_path: str | None = None,
        tosa_version: str = "1.0",
        tosa_extensions: Optional[List[str]] = None,
    ):
        if tosa_extensions is None:
            tosa_extensions = []

        self.tosa_spec = TosaSpecification.create_from_string(
            "TOSA-"
            + tosa_version
            + "+"
            + ("INT" if quantize else "FP")
            + "".join([f"+{ext}" for ext in tosa_extensions]),
        )

        compile_spec = common.get_tosa_compile_spec(
            self.tosa_spec, custom_path=custom_path
        )
        super().__init__(
            module,
            test_data,
            None,
            compile_spec,
            None,
            use_to_edge_transform_and_lower=False,
        )

        # Delete most of the pipeline
        self.pop_stage("check.exir")
        self.pop_stage("partition")
        self.pop_stage("check_not.exir")
        self.pop_stage("check_count.exir")
        self.pop_stage("to_executorch")
        self.pop_stage("check.aten")

        if quantize:
            self.add_stage(self.tester.quantize, pos=0)

        # Add checks/check_not's if given
        if ops_before_pass:
            self.add_stage(self.tester.check_count, ops_before_pass, suffix="before")
        if ops_not_before_pass:
            self.add_stage(self.tester.check_not, ops_not_before_pass, suffix="before")
        test_pass_stage = RunPasses(  # type: ignore[arg-type]
            pass_list, pass_functions, passes_with_exported_program  # type: ignore[arg-type]
        )  # Legacy pass APIs expose callable classes rather than ExportPass subclasses

        self.add_stage(self.tester._verify_metadata_propagation_pre)
        self.add_stage(self.tester.run_passes, test_pass_stage)
        self.add_stage(self.tester._verify_metadata_propagation_post)

        if ops_after_pass:
            self.add_stage(self.tester.check_count, ops_after_pass, suffix="after")
        if ops_not_after_pass:
            self.add_stage(self.tester.check_not, ops_not_after_pass, suffix="after")
        self.add_stage(
            self.tester.run_method_and_compare_outputs,
            inputs=self.test_data,
        )

    def run(self):
        with TosaLoweringContext(self.tosa_spec):
            super().run()


class TransformAnnotationPassPipeline(TOSAPipeline, Generic[T]):
    """Runs transform_for_annotation_pipeline passes directly on an exported
    program and checks output.

    Attributes:
        module: The module which the pipeline is applied to.
        test_data: Data used for testing the module.

        custom_path : Path to dump intermediate artifacts such as tosa and pte to.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        custom_path: str | None = None,
        tosa_version: str = "1.0",
        tosa_extensions: Optional[List[str]] = None,
    ):
        if tosa_extensions is None:
            tosa_extensions = []

        tosa_spec = TosaSpecification.create_from_string(
            "TOSA-"
            + tosa_version
            + "+INT"
            + "".join([f"+{ext}" for ext in tosa_extensions]),
        )

        compile_spec = common.get_tosa_compile_spec(tosa_spec, custom_path=custom_path)
        super().__init__(
            module,
            test_data,
            None,
            compile_spec,
            None,
            use_to_edge_transform_and_lower=True,
        )
        self.add_stage_after(
            "export", self.tester.run_transform_for_annotation_pipeline
        )

        # Delete most of the pipeline
        self.pop_stage("check_not.exir")
        self.pop_stage("check_count.exir")
        self.pop_stage("to_executorch")
        self.pop_stage("to_edge_transform_and_lower")
        self.pop_stage("check.aten")
        self.add_stage(
            self.tester.run_method_and_compare_outputs,
            inputs=test_data,
            run_eager_mode=True,
        )


class QuantizationPipeline(TOSAPipeline, Generic[T]):
    """Runs quantization and checks that appropriate nodes are annotated with an
    expected quantization-spec.

    Attributes:
        module: The module which the pipeline is applied to.
        test_data: Data used for testing the module.
        quantizer: The quantizer to use for quantization.
        qspecs: Annotations to check for after quantization. A dict mapping
            operator names to a dict mapping QuantizationSpec (or None) to the number of times
            that spec should appear in the graph. A None QuantizationSpec indicates that the
            operator should not be quantized.
        input_qspecs: Annotations to check for after quantization on inputs.
        output_qspecs: Annotations to check for after quantization on outputs.
        custom_path : Path to dump intermediate artifacts to.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        quantizer: TOSAQuantizer,
        qspecs: Optional[Dict[str, Dict[QuantizationSpec | None, int]]] = None,
        input_qspecs: Optional[Dict[QuantizationSpec | None, int]] = None,
        output_qspecs: Optional[Dict[QuantizationSpec | None, int]] = None,
        custom_path: Optional[str] = None,
        fold_quantize: bool = True,
    ):
        tosa_spec = quantizer.tosa_spec
        compile_spec = common.get_tosa_compile_spec(tosa_spec, custom_path=custom_path)
        super().__init__(
            module,
            test_data,
            None,
            compile_spec,
            None,
            use_to_edge_transform_and_lower=True,
        )
        # TODO sort out typing
        quant_stage = Quantize(quantizer, quantization_config=quantizer.global_config, fold_quantize=fold_quantize)  # type: ignore[arg-type]
        self.add_stage(self.tester.quantize, quant_stage, pos=0)

        # Delete most of the pipeline
        self.pop_stage("check_count.exir")
        self.pop_stage("to_executorch")
        self.pop_stage("to_edge_transform_and_lower")
        self.pop_stage("check.aten")
        self.add_stage_after(
            "export",
            self.tester.check_quantization_annotation,
            qspecs,
            input_qspecs,
            output_qspecs,
        )


class OpNotSupportedPipeline(TOSAPipeline, Generic[T]):
    """Runs the partitioner on a module and checks that ops are not delegated to
    test SupportedTOSAOperatorChecks.

    Attributes:
        module: The module which the pipeline is applied to.
        test_data: Data with a representative shape which the operator_check is performed on.
        tosa_version: The TOSA-version which to test for.

        non_delegated_ops : Exir ops expected not to be delegated.
        n_expected_delegates : Number of delegate calls (0 in the usual case).
        custom_path : Path to dump intermediate artifacts such as tosa and pte to.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        non_delegated_ops: Dict[str, int],
        n_expected_delegates: int = 0,
        custom_path: str | None = None,
        quantize: Optional[bool] = False,
        u55_subset: Optional[bool] = False,
        tosa_version: str = "1.0",
        tosa_extensions: Optional[List[str]] = None,
    ):
        if tosa_extensions is None:
            tosa_extensions = []

        tosa_spec = TosaSpecification.create_from_string(
            "TOSA-"
            + tosa_version
            + ("+INT" if quantize else "+FP")
            + ("+u55" if u55_subset else "")
            + "".join([f"+{ext}" for ext in tosa_extensions]),
        )

        compile_spec: ArmCompileSpec = common.get_tosa_compile_spec(
            tosa_spec,
            custom_path=custom_path,
        )
        super().__init__(
            module,
            test_data,
            [],
            compile_spec,
            [],
        )

        if tosa_spec.support_integer():
            quantizer = create_quantizer(compile_spec)
            quantizer.set_global(get_symmetric_quantization_config())
            quant_stage = Quantize(quantizer)
            self.add_stage(self.tester.quantize, quant_stage, pos=0)

        self.change_args("check_not.exir", [])
        self.change_args(
            "check_count.exir",
            {
                "torch.ops.higher_order.executorch_call_delegate": n_expected_delegates,
                **non_delegated_ops,
            },
        )
        self.pop_stage("to_executorch")


class VgfPipeline(BasePipeline, Generic[T]):
    """Lowers a graph based on TOSA spec (with or without quantization) and
    converts TOSA to VFG.

    Attributes:
       module: The module which the pipeline is applied to.
       test_data: Data used for quantizing and testing the module.

       aten_ops: Aten dialect ops expected to be found in the graph after export.
       exir_ops: Exir dialect ops expected to be found in the graph after to_edge.
       if not using use_edge_to_transform_and_lower.

       run_on_vulkan_runtime: Whether to test VGF output on VKML runtime.
       compare_outputs: Whether to compare VKML runtime outputs with reference
           outputs. If False, skip reference execution and output comparison.
           Defaults to True.

       vgf_compiler_flags: Optional compiler flags.
       is_qat: Whether to prepare the model for quantization-aware training instead of PTQ.

       tosa_version: A string for identifying the TOSA version.
       tosa_spec: Optional override for the TOSA specification.

       use_edge_to_transform_and_lower: Selects betweeen two possible ways of lowering the module.
       custom_path : Path to dump intermediate artifacts such as tosa and pte to.
       n_expected_delegates: Number of delegate calls expected after
       partitioning.
       forbidden_tosa_dtypes: TOSA DType values to reject in emitted flatbuffers,
           e.g. [DType.FP32, DType.FP16]. Import DType from this module.
           Defaults to None, which disables the check.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        aten_op: str | List[str],
        exir_op: Optional[str | List[str]] = None,
        run_on_vulkan_runtime: bool = True,
        vgf_compiler_flags: Optional[str] = "",
        quantize: bool = True,
        symmetric_io_quantization: bool = False,
        per_channel_quantization: bool = True,
        use_to_edge_transform_and_lower: bool = True,
        custom_path: str | None = None,
        tosa_debug_mode: Optional[ArmCompileSpec.DebugMode] = None,
        atol: float = 1e-03,
        rtol: float = 1e-03,
        qtol: int = 1,
        dynamic_shapes: Optional[Tuple[Any]] = None,
        transform_passes: Optional[
            Union[Sequence[PassType], Dict[str, Sequence[PassType]]]
        ] = None,
        tosa_version: str | None = None,
        tosa_extensions: Optional[List[str]] = None,
        tosa_spec: TosaSpecification | str | None = None,
        fold_quantize: bool = True,
        preserve_io_quantization: bool = False,
        alias_buffer_mutations: bool = False,
        n_expected_delegates: int = 1,
        is_qat: bool = False,
        compare_outputs: bool = True,
        forbidden_tosa_dtypes: list[int] | None = None,
    ):
        if is_qat and not quantize:
            raise ValueError("QAT requires quantize=True.")

        self.forbidden_tosa_dtypes = forbidden_tosa_dtypes or []
        custom_path = self._configure_tosa_dtype_check(custom_path)

        if tosa_spec is None:
            if tosa_version is None:
                tosa_version = str(VgfCompileSpec().tosa_spec)
            if tosa_extensions is None:
                if "FP" in tosa_version:
                    tosa_extensions = ["bf16"]
                else:
                    tosa_extensions = []
            tosa_spec = TosaSpecification.create_from_string(
                tosa_version + "".join([f"+{ext}" for ext in tosa_extensions])
            )
        elif isinstance(tosa_spec, str):
            tosa_spec = TosaSpecification.create_from_string(tosa_spec)
        compile_spec = common.get_vgf_compile_spec(
            tosa_spec,
            compiler_flags=vgf_compiler_flags,
            custom_path=custom_path,
            tosa_debug_mode=tosa_debug_mode,
            preserve_io_quantization=preserve_io_quantization,
            alias_buffer_mutations=alias_buffer_mutations,
        )

        super().__init__(
            module,
            test_data,
            aten_op,
            compile_spec,
            exir_op,
            use_to_edge_transform_and_lower,
            dynamic_shapes,
            transform_passes=transform_passes,
        )
        self.change_args(
            "check_count.exir",
            {"torch.ops.higher_order.executorch_call_delegate": n_expected_delegates},
        )

        remove_torch_quant_nodes_stage = (
            "to_edge_transform_and_lower"
            if use_to_edge_transform_and_lower
            else "partition"
        )

        self._add_tosa_dtype_check_stage(remove_torch_quant_nodes_stage)

        if quantize:
            quantizer = VgfQuantizer(compile_spec)
            quantization_config = get_symmetric_quantization_config(
                is_per_channel=per_channel_quantization,
                is_qat=is_qat,
            )
            if symmetric_io_quantization:
                quantizer.set_io(quantization_config)
            quant_stage = Quantize(
                quantizer,
                quantization_config,
                is_qat=is_qat,
                fold_quantize=fold_quantize,
            )

            self.add_stage(self.tester.quantize, quant_stage, pos=0)

            if _has_quantizable_inputs(test_data):
                # only add stages if we have quantizable input
                self.add_stage_after(
                    "quantize",
                    self.tester.check,
                    [
                        "torch.ops.quantized_decomposed.dequantize_per_tensor.default",
                        "torch.ops.quantized_decomposed.quantize_per_tensor.default",
                    ],
                    suffix="quant_nodes",
                )
                self.add_stage_after(
                    remove_torch_quant_nodes_stage,
                    self.tester.check_not,
                    [
                        "torch.ops.quantized_decomposed.dequantize_per_tensor.default",
                        "torch.ops.quantized_decomposed.quantize_per_tensor.default",
                    ],
                    suffix="quant_nodes",
                )
        else:
            self.add_stage_after(
                "export",
                self.tester.check_not,
                [
                    "torch.ops.quantized_decomposed.dequantize_per_tensor.default",
                    "torch.ops.quantized_decomposed.quantize_per_tensor.default",
                ],
                suffix="quant_nodes",
            )

        # For pure INT lowering, outer exir Q/DQ nodes remain in the graph because we can't partition them.
        # In INT+FP lowering, we partition these these nodes, so a check is added to verify that.
        if tosa_spec.support_integer() and tosa_spec.support_float():
            self.add_stage_after(
                remove_torch_quant_nodes_stage,
                self.tester.check_not,
                [
                    "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default",
                    "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default",
                    "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_channel_default",
                    "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_channel_default",
                ],
                suffix="exir_quant_nodes",
            )

        if run_on_vulkan_runtime:
            self.add_stage(self.tester.serialize)
            self.add_stage(
                self.tester.run_method_and_compare_outputs,
                atol=atol,
                rtol=rtol,
                qtol=qtol,
                inputs=self.test_data,
                compare_outputs=compare_outputs,
            )
        self.run_on_vulkan_runtime = run_on_vulkan_runtime

    def _configure_tosa_dtype_check(self, custom_path: str | None) -> str | None:
        """Configure a private directory for the optional TOSA dtype check."""
        self._tosa_dtype_artifact_path: Path | None = None
        self._tosa_dtype_temporary_directory: tempfile.TemporaryDirectory | None = None
        if not self.forbidden_tosa_dtypes:
            return custom_path

        artifact_parent = custom_path or common.maybe_get_tosa_artifact_path(
            allow_unresolved=True
        )
        if artifact_parent is None:
            self._tosa_dtype_temporary_directory = tempfile.TemporaryDirectory(
                prefix="vgf_dtype_check_"
            )
            self._tosa_dtype_artifact_path = Path(
                self._tosa_dtype_temporary_directory.name
            )
        else:
            Path(artifact_parent).mkdir(parents=True, exist_ok=True)
            self._tosa_dtype_artifact_path = Path(
                tempfile.mkdtemp(prefix="vgf_dtype_check_", dir=artifact_parent)
            )
        return str(self._tosa_dtype_artifact_path)

    def _add_tosa_dtype_check_stage(self, stage_id: str) -> None:
        """Validate datatypes and add the check after lowering."""
        for dtype in self.forbidden_tosa_dtypes:
            if dtype not in range(len(ts.DTypeNames)):
                raise ValueError(f"Expected a TOSA DType value, got {dtype!r}.")
        if self.forbidden_tosa_dtypes:
            self.add_stage_after(stage_id, self._assert_no_forbidden_tosa_dtypes)

    def _assert_no_forbidden_tosa_dtypes(self) -> None:
        """Reject forbidden tensor datatypes in all emitted TOSA flatbuffers."""
        if self._tosa_dtype_artifact_path is None:
            raise RuntimeError("No TOSA artifact directory configured for dtype check.")

        tosa_paths = sorted(self._tosa_dtype_artifact_path.glob("*.tosa"))
        if not tosa_paths:
            raise AssertionError(
                f"No TOSA flatbuffers found in {self._tosa_dtype_artifact_path}."
            )

        forbidden_tensors = []
        for tosa_path in tosa_paths:
            tosa_graph = TosaGraph.GetRootAsTosaGraph(tosa_path.read_bytes(), 0)
            for region_index in range(tosa_graph.RegionsLength()):
                region = tosa_graph.Regions(region_index)
                for block_index in range(region.BlocksLength()):
                    block = region.Blocks(block_index)
                    for tensor_index in range(block.TensorsLength()):
                        tensor = block.Tensors(tensor_index)
                        if tensor.Type() in self.forbidden_tosa_dtypes:
                            forbidden_tensors.append(
                                f"{tosa_path.name}: {tensor.Name().decode()} "
                                f"({ts.DTypeNames[tensor.Type()]})"
                            )

        if forbidden_tensors:
            raise AssertionError(
                "VGF TOSA artifacts contain forbidden tensor datatypes:\n"
                + "\n".join(forbidden_tensors)
            )


class VgfPipelineFP8(VgfPipeline[T]):
    """Test FP8 VGF execution and the expected CPU reference availability.

    Cases with a CPU reference compare outputs normally. Cases without one
    execute VGF first, then check the missing CPU kernel separately. Compiler
    and runtime errors always fail the test. A newly supported CPU reference
    also fails, prompting the case to enable output comparison.

    """

    def __init__(
        self,
        module: torch.nn.Module,
        test_data: T,
        aten_op: str | List[str],
        exir_op: Optional[str | List[str]] = None,
        *,
        expect_missing_reference: bool = False,
        **kwargs: Any,
    ) -> None:
        """Configure an unquantized FP8 VGF test.

        Args:
            module (torch.nn.Module): Module to test.
            test_data (T): Inputs used for export and execution.
            aten_op (str | List[str]): Expected ATen operators.
            exir_op (Optional[str | List[str]]): Expected edge operators.
            expect_missing_reference (bool): Expect an unsupported FP8 CPU
                kernel instead of comparing outputs. Defaults to False.
            **kwargs (Any): Additional VgfPipeline options, excluding runtime
                enablement, quantization, TOSA extensions, and comparison.

        """
        super().__init__(
            module,
            test_data,
            aten_op,
            exir_op,
            run_on_vulkan_runtime=True,
            quantize=False,
            tosa_extensions=["fp8e4m3", "fp8e5m2"],
            compare_outputs=not expect_missing_reference,
            **kwargs,
        )
        if expect_missing_reference:
            self.add_stage(self._check_missing_reference)

    def _check_missing_reference(self) -> None:
        reference_stage = self.tester.stages[StageType.INITIAL_MODEL]
        assert reference_stage is not None
        reference_inputs = copy.deepcopy(self.test_data)
        try:
            reference_stage.run_artifact(reference_inputs)
        except NotImplementedError as error:
            if "not implemented for 'Float8_" not in str(error):
                raise
        else:
            raise AssertionError(
                "The FP8 CPU reference now succeeds. Set "
                "expect_missing_reference=False to enable output comparison."
            )
