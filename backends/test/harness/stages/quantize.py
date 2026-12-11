# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Callable, Optional, Sequence, Tuple

import torch

from executorch.backends.test.harness.stages.stage import Stage, StageType
from executorch.backends.transforms.duplicate_dynamic_quant_chain import (
    DuplicateDynamicQuantChainPass,
)

from torch.export import export

from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)
from torchao.quantization.pt2e.quantizer import Quantizer
from torchao.quantization.quant_api import quantize_
from torchao.utils import unwrap_tensor_subclass


class Quantize(Stage):
    def supports_dynamic_shapes(self) -> bool:
        return type(self).run is Quantize.run

    def __init__(
        self,
        quantizer: Optional[Quantizer] = None,
        quantization_config: Optional[Any] = None,
        calibrate: bool = True,
        calibration_samples: Optional[Sequence[Any]] = None,
        is_qat: Optional[bool] = False,
        set_global: bool = True,
        fold_quantize: bool = True,
    ):
        self.quantizer = quantizer
        self.quantization_config = quantization_config
        self.calibrate = calibrate
        self.calibration_samples = calibration_samples
        self.fold_quantize = fold_quantize

        if self.quantization_config is not None and set_global:
            self.quantizer.set_global(self.quantization_config)

        self.converted_graph = None
        self.is_qat = is_qat

    def stage_type(self) -> str:
        return StageType.QUANTIZE

    def run(
        self,
        artifact: torch.nn.Module,
        inputs: Optional[Tuple[torch.Tensor]],
        dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any] | None = None,
    ) -> None:
        assert inputs is not None
        if self.is_qat:
            artifact.train()
        captured_graph = export(
            artifact, inputs, dynamic_shapes=dynamic_shapes, strict=True
        ).module()

        assert isinstance(captured_graph, torch.fx.GraphModule)

        if self.is_qat:
            prepared = prepare_qat_pt2e(captured_graph, self.quantizer)
        else:
            prepared = prepare_pt2e(captured_graph, self.quantizer)

        if self.calibrate:
            # Calibrate prepared model to provide data to quantization observers.
            if self.calibration_samples is not None:
                for inp in self.calibration_samples:
                    prepared(*inp)
            else:
                prepared(*inputs)

        converted = convert_pt2e(prepared, fold_quantize=self.fold_quantize)
        DuplicateDynamicQuantChainPass()(converted)

        self.converted_graph = converted

    @property
    def artifact(self) -> torch.fx.GraphModule:
        return self.converted_graph

    @property
    def graph_module(self) -> str:
        return self.converted_graph

    def run_artifact(self, inputs):
        return self.converted_graph.forward(*inputs)


class Quantize_(Stage):
    """
    TorchAO quantization stage using the quantize_ API.
    """

    def __init__(
        self,
        config: Any,
        filter_fn: Optional[Callable[[torch.nn.Module, str], bool]] = None,
    ):
        """
        Args:
            config: TorchAO quantization config (e.g., Int4WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig)
            filter_fn: Optional filter function to select which modules to quantize
        """
        self.config = config
        self.filter_fn = filter_fn
        self.quantized_module = None

    def stage_type(self) -> str:
        return StageType.QUANTIZE

    def run(
        self, artifact: torch.nn.Module, inputs: Optional[Tuple[torch.Tensor]]
    ) -> None:
        # Apply quantize_ to the model
        quantize_(artifact, self.config, self.filter_fn)

        # Unwrap tensor subclasses for export compatibility
        unwrap_tensor_subclass(artifact)

        self.quantized_module = artifact

    @property
    def artifact(self) -> torch.nn.Module:
        return self.quantized_module

    @property
    def graph_module(self) -> torch.nn.Module:
        return self.quantized_module

    def run_artifact(self, inputs):
        return self.quantized_module.forward(*inputs)
