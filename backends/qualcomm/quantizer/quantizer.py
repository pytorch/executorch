# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import itertools
import logging
import operator
from dataclasses import dataclass
from enum import IntEnum, unique
from functools import partial
from operator import attrgetter
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

# To support quantize op lowering in AOT
try:
    import executorch.kernels.quantized  # noqa[F401]
except:
    logging.info(
        "Failed to load quantized_aot_lib. To run on LPAI backend, please make sure that quantized_aot_lib is accessible."
    )
import torch
from executorch.backends.qualcomm._passes.qnn_pass_manager import (
    get_qnn_pass_manager_cls,
)

from executorch.backends.qualcomm.quantizer.backend_opinfo_adapter import (
    constraints_loader,
    get_backend_opinfo,
)

from executorch.backends.qualcomm.quantizer.registry_loader import (
    load_backend_rules_and_constraints,
)
from executorch.backends.qualcomm.quantizer.validators import NormalizedConstraints

from executorch.backends.qualcomm.serialization.qc_schema import (
    _soc_info_table,
    HtpArch,
    QcomChipset,
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.utils.constants import (
    QCOM_CONVERTED_LINEAR,
    QCOM_QUANT_ANNOTATION_KEY,
)
from executorch.backends.qualcomm.utils.qnn_sdk_setup import disable_mkldnn_on_amd
from torch._ops import OpOverload

from torch.fx import GraphModule
from torch.fx.passes.utils.source_matcher_utils import get_source_partitions
from torchao.quantization.pt2e import UniformQuantizationObserverBase
from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    Quantizer,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.utils import get_new_attr_name_with_prefix

from .conv_bn import annotate_conv_bn_partitions

from .qconfig import (
    get_16a16w_qnn_ptq_config,
    get_16a2w_qnn_ptq_config,
    get_16a2w_qnn_qat_config,
    get_16a4w_qnn_ptq_config,
    get_16a4w_qnn_qat_config,
    get_16a8w_qnn_ptq_config,
    get_16a8w_qnn_qat_config,
    get_8a4w_qnn_ptq_config,
    get_8a8w_qnn_ptq_config,
    get_8a8w_qnn_qat_config,
    get_fp16a8w_per_channel_quant_config,
    get_fp16a8w_qat_per_channel_quant_config,
    get_fp16a8w_qnn_ptq_config,
    get_fp16a8w_qnn_qat_config,
    get_ptq_per_block_quant_config,
    get_ptq_per_channel_quant_config,
    get_qat_per_block_quant_config,
    get_qat_per_channel_quant_config,
    QuantizationConfig,
)


# To bypass the meta internal test error
get_default_16bit_qnn_ptq_config = get_16a16w_qnn_ptq_config

__all__ = [
    "QnnQuantizer",
    "QuantDtype",
    "get_16a2w_qnn_ptq_config",
    "get_16a2w_qnn_qat_config",
    "get_16a4w_qnn_ptq_config",
    "get_16a8w_qnn_ptq_config",
    "get_16a8w_qnn_qat_config",
    "get_16a16w_qnn_ptq_config",
    "get_8a8w_qnn_ptq_config",
    "get_8a8w_qnn_qat_config",
    "get_8a4w_qnn_ptq_config",
    "get_16a4w_qnn_qat_config",
    "get_ptq_per_block_quant_config",
]


@unique
class QuantDtype(IntEnum):
    """
    bits of activation and bits of weight
    """

    use_16a16w = 0
    use_16a8w = 1
    use_16a4w = 2
    use_16a4w_block = 3
    use_8a8w = 4
    use_8a4w = 5
    use_fp16a8w = 6
    use_16a2w = 7


QUANT_CONFIG_DICT = {
    # PTQ
    (QuantDtype.use_16a16w, False): (
        get_16a16w_qnn_ptq_config,
        partial(
            get_ptq_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int16,
        ),
        None,
    ),
    (QuantDtype.use_16a8w, False): (
        get_16a8w_qnn_ptq_config,
        partial(
            get_ptq_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int8,
        ),
        None,
    ),
    (QuantDtype.use_16a4w, False): (
        get_16a4w_qnn_ptq_config,
        partial(
            get_ptq_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int4,
        ),
        None,
    ),
    (QuantDtype.use_16a2w, False): (
        get_16a2w_qnn_ptq_config,
        partial(
            get_ptq_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int2,
        ),
        None,
    ),
    (QuantDtype.use_16a4w_block, False): (
        get_16a4w_qnn_ptq_config,
        partial(
            get_ptq_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int4,
        ),
        partial(
            get_ptq_per_block_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int4,
        ),
    ),
    (QuantDtype.use_8a8w, False): (
        get_8a8w_qnn_ptq_config,
        partial(get_ptq_per_channel_quant_config),
        None,
    ),
    (QuantDtype.use_8a4w, False): (
        get_8a4w_qnn_ptq_config,
        partial(
            get_ptq_per_channel_quant_config,
            act_dtype=torch.uint8,
            weight_dtype=torch.int4,
        ),
        None,
    ),
    (QuantDtype.use_fp16a8w, False): (
        get_fp16a8w_qnn_ptq_config,
        get_fp16a8w_per_channel_quant_config,
        None,
    ),
    (QuantDtype.use_fp16a8w, True): (
        get_fp16a8w_qnn_qat_config,
        get_fp16a8w_qat_per_channel_quant_config,
        None,
    ),
    # QAT,
    (QuantDtype.use_16a4w, True): (
        get_16a4w_qnn_qat_config,
        partial(
            get_qat_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int4,
        ),
        None,
    ),
    (QuantDtype.use_16a2w, True): (
        get_16a2w_qnn_qat_config,
        partial(
            get_qat_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int2,
        ),
        None,
    ),
    (QuantDtype.use_16a4w_block, True): (
        get_16a4w_qnn_qat_config,
        partial(
            get_qat_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int4,
        ),
        partial(
            get_qat_per_block_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int4,
        ),
    ),
    (QuantDtype.use_8a8w, True): (
        get_8a8w_qnn_qat_config,
        partial(get_qat_per_channel_quant_config),
        None,
    ),
    (QuantDtype.use_16a8w, True): (
        get_16a8w_qnn_qat_config,
        partial(
            get_qat_per_channel_quant_config,
            act_dtype=torch.uint16,
            weight_dtype=torch.int8,
        ),
        None,
    ),
}


@dataclass
class ModuleQConfig:
    quant_dtype: QuantDtype = QuantDtype.use_8a8w
    is_qat: bool = False
    is_conv_per_channel: bool = False
    is_linear_per_channel: bool = False
    is_embedding_per_channel: bool = False
    act_observer: Optional[UniformQuantizationObserverBase] = None
    act_symmetric: bool = False
    eps: Optional[float] = None

    def __post_init__(self):
        if (self.quant_dtype, self.is_qat) not in QUANT_CONFIG_DICT:
            raise RuntimeError(
                f"the quant config, (quant_dtype: {self.quant_dtype}, is_qat: {self.is_qat}) is not support"
            )
        (
            quant_config_func,
            per_channel_quant_config_func,
            per_block_quant_config_func,
        ) = QUANT_CONFIG_DICT[(self.quant_dtype, self.is_qat)]
        self.quant_config = (
            quant_config_func(
                act_symmetric=self.act_symmetric,
                act_observer=self.act_observer,
                eps=self.eps,
            )
            if self.act_observer
            else quant_config_func(act_symmetric=self.act_symmetric, eps=self.eps)
        )

        # Assume per_channel_quant/per_block_quant only happen on axis_0 or axis_1, increase the range if there's a need
        potential_axis = 2

        self.per_channel_quant_config_list = []
        for i in range(potential_axis):
            self.per_channel_quant_config_list.append(
                (
                    per_channel_quant_config_func(
                        act_symmetric=self.act_symmetric,
                        act_observer=self.act_observer,
                        ch_axis=i,
                        eps=self.eps,
                    )
                    if self.act_observer
                    else per_channel_quant_config_func(
                        act_symmetric=self.act_symmetric, ch_axis=i, eps=self.eps
                    )
                )
            )

        # Key is the node target, and value is the axis to perform per channel quantization
        self.op_axis_dict = {
            torch.ops.aten.conv1d.default: 0,
            torch.ops.aten.conv2d.default: 0,
            torch.ops.aten.conv3d.default: 0,
            torch.ops.aten.conv_transpose2d.input: 1,
            torch.ops.aten.conv_transpose3d.input: 1,
            torch.ops.aten.linear.default: 0,
            torch.ops.aten.embedding.default: 0,
        }

        self.use_per_channel_weight_quant_ops = {}
        if self.is_conv_per_channel:
            conv_ops = [
                torch.ops.aten.conv1d.default,
                torch.ops.aten.conv2d.default,
                torch.ops.aten.conv3d.default,
                torch.ops.aten.conv_transpose2d.input,
                torch.ops.aten.conv_transpose3d.input,
            ]
            self.use_per_channel_weight_quant_ops.update(
                {k: self.op_axis_dict[k] for k in conv_ops if k in self.op_axis_dict}
            )
        if self.is_linear_per_channel:
            linear_ops = [torch.ops.aten.linear.default]
            self.use_per_channel_weight_quant_ops.update(
                {k: self.op_axis_dict[k] for k in linear_ops if k in self.op_axis_dict}
            )
        if self.is_embedding_per_channel:
            embedding_ops = [torch.ops.aten.embedding.default]
            self.use_per_channel_weight_quant_ops.update(
                {
                    k: self.op_axis_dict[k]
                    for k in embedding_ops
                    if k in self.op_axis_dict
                }
            )
            for pcq_config in self.per_channel_quant_config_list:
                pcq_config.per_channel_embedding = True

        if per_block_quant_config_func:
            self.per_block_quant_config_list = []
            for i in range(potential_axis):
                self.per_block_quant_config_list.append(
                    (
                        per_block_quant_config_func(
                            act_symmetric=self.act_symmetric,
                            act_observer=self.act_observer,
                            ch_axis=i,
                        )
                        if self.act_observer
                        else per_block_quant_config_func(
                            act_symmetric=self.act_symmetric, ch_axis=i
                        )
                    )
                )


class QnnQuantizer(Quantizer):
    """
    QnnQuantizer is a quantization annotator designed for QNN backends.
    It utilizes the rules_map found in the respective {backend}_rules.py file,
    which is a dictionary that links OpOverload to both annotator and validation functions.
    This mapping guides how each node is annotated and validated for quantization.

    During validation, the backend_opinfo pybind library containing operation details
    from the QNN SDK is used to verify quantization constraints and maintain backend compatibility.
    This library is available with QNN SDK version 2.41 or later.
    If the library is unavailable, QnnQuantizer will not validate quantization constraints for operations.

    Args:
        backend: QnnQuantizer uses the backend_type to dynamically load the appropriate backend rules as needed.
        soc_model:
            QnnQuantizer checks each operation according to the soc_model.
            For an FCB target list, validation uses the target with the lowest HTP architecture.
        strict:
          When enabled (default), the validation stage raises a ValueError if quantization constraints are not met.
          In this mode, all quantization constraints must be satisfied to fully delegate to the QNN Backend.
          When disabled, only warnings will be logged.

    Example usage:
        quantizer = QnnQuantizer(
            backend=QnnExecuTorchBackendType.kHtpBackend,
            soc_model=QcomChipset.SM8750
        )
        quantizer.set_default_quant_config(
            quant_dtype=QuantDtype.use_8a8w,
            is_qat=False,
            is_conv_per_channel=True,
            is_linear_per_channel=True,
            act_observer=MovingAverageMinMaxObserver,
        )
        quantizer.set_block_size_map({"conv2d": (1, 128, 1, 1)})
        quantizer.set_submodule_qconfig_list([
            (get_submodule_type_predicate("Add"), ModuleQConfig(quant_dtype=QuantDtype.use_16a4w))
        ])
        quantizer.add_custom_quant_annotations(...)
        quantizer.add_discard_nodes([node.name to skip annotation])
        quantizer.add_discard_ops([node.target to skip annotation])

    """

    def __init__(
        self,
        backend: QnnExecuTorchBackendType = QnnExecuTorchBackendType.kHtpBackend,
        soc_model: Union[QcomChipset, Sequence[QcomChipset]] = QcomChipset.SM8750,
        strict: bool = True,
    ):
        super().__init__()
        self.strict = strict
        self.backend = backend
        self.soc_models = (
            (soc_model,) if isinstance(soc_model, QcomChipset) else tuple(soc_model)
        )
        if not self.soc_models:
            raise ValueError("soc_model must not be empty")
        if len(self.soc_models) > 1 and backend != QnnExecuTorchBackendType.kHtpBackend:
            raise ValueError(
                "multiple soc_model (FCB) is only supported for HTP backend"
            )
        least_capable_soc_model = min(
            self.soc_models,
            key=lambda model: _soc_info_table[model].htp_info.htp_arch,
        )
        self.soc_info = _soc_info_table[least_capable_soc_model]

        # Lazy load rules and constraints of current backend
        self._rules_map, self._constraint_cache = load_backend_rules_and_constraints(
            str(backend)
        )
        self.supported_ops: Set[OpOverload] = set(self._rules_map.keys())
        self.quant_ops: Set[OpOverload] = self.supported_ops.copy()

        # Applied when the quantizer is built, because that is upstream of calibration, and
        # calibration runs the model eagerly. The AMD crash this prevents needs a real
        # convolution, so a guard applied at lowering time comes after the risk has passed.
        disable_mkldnn_on_amd()

        # Validate against the least capable FCB target.
        self.backend_opinfo = get_backend_opinfo(str(backend), least_capable_soc_model)

        self.default_quant_config = ModuleQConfig()
        self.submodule_qconfig_list: List[
            Tuple[Callable[[torch.fx.Node], bool], ModuleQConfig]
        ] = []

        self.block_size_map = {}
        # Block sizes of linears lowered as conv2d, keyed by conv node name.
        # Rebuilt on every transform_for_annotation call.
        self._converted_block_sizes: Dict[str, Tuple] = {}
        self.custom_quant_annotations: Sequence[Callable] = []
        self.discard_nodes: Set[str] = set()
        self._recipe = None
        self._convert_linear_to_conv2d = False

    @property
    def recipe(self):
        return self._recipe

    def _get_quant_range(self, node):
        if quant_info := node.meta.get(QCOM_QUANT_ANNOTATION_KEY, None):
            try:
                # SharedQuantizationSpec has not quant info, so we need to find source node
                # that this node is sharing quant info with and use source node's quant info.
                qspec = quant_info.output_qspec
                while isinstance(qspec, SharedQuantizationSpec):
                    edge_or_node = qspec.edge_or_node
                    if isinstance(edge_or_node, tuple):
                        input_node, user_node = edge_or_node
                        shared_info = user_node.meta[QCOM_QUANT_ANNOTATION_KEY]
                        qspec = shared_info.input_qspec_map[input_node]
                    else:
                        shared_info = edge_or_node.meta[QCOM_QUANT_ANNOTATION_KEY]
                        qspec = shared_info.output_qspec
                dtype_info = torch.iinfo(qspec.dtype)
            except:
                logging.warning(f"Could not resolve quant range for node: {node.name}")
                return

            quant_range = (
                dtype_info.max if qspec.quant_max is None else qspec.quant_max
            ) - (dtype_info.min if qspec.quant_min is None else qspec.quant_min)
            return quant_range

    def _get_candidates_with_infinity_args(self, graph_module: GraphModule):
        binary_op_sources = [
            operator.add,
            operator.sub,
            operator.mul,
            operator.truediv,
            torch.add,
            torch.sub,
            torch.mul,
            torch.div,
            "add",
            "sub",
            "mul",
            "truediv",
        ]
        src_partitions = get_source_partitions(graph_module.graph, binary_op_sources)
        src_partitions = list(itertools.chain(*src_partitions.values()))
        return {sp.nodes[0].target for sp in src_partitions} | {
            torch.ops.aten.masked_fill.Scalar,
            torch.ops.aten.masked_fill.Tensor,
            torch.ops.aten.scalar_tensor.default,
        }

    def _replace_inf(self, graph_module: GraphModule) -> GraphModule:
        candidates = self._get_candidates_with_infinity_args(graph_module)
        for node in graph_module.graph.nodes:
            if all(
                [
                    node.op == "call_function",
                    node.target in candidates,
                    quant_range := self._get_quant_range(node),
                ]
            ):
                arg_list = list(node.args)
                for index, arg in enumerate(arg_list):
                    if isinstance(arg, (int, float)):
                        if arg >= torch.finfo(torch.float16).max:
                            arg_list[index] = quant_range
                        elif arg <= torch.finfo(torch.float16).min:
                            arg_list[index] = -quant_range

                node.args = tuple(arg_list)
            elif node.op == "get_attr":
                constant_tensor = attrgetter(node.target)(graph_module)
                if (
                    torch.is_tensor(constant_tensor)
                    and constant_tensor.is_floating_point()
                ):
                    # Anything smaller than float16.min, which covers float32.min and float(-inf)
                    min_value = torch.finfo(torch.float16).min
                    # Anything larger than float16.max, which covers float32.max and float(inf)
                    max_value = torch.finfo(torch.float16).max

                    quant_min, quant_max = float("inf"), float("-inf")
                    for source_node in node.users:
                        if quant_range := self._get_quant_range(source_node):
                            quant_min = min(quant_min, -quant_range)
                            quant_max = max(quant_max, quant_range)

                    if quant_min != float("inf") and quant_max != float("-inf"):
                        # Inplace update
                        with torch.no_grad():
                            constant_tensor[constant_tensor <= min_value] = quant_min
                            constant_tensor[constant_tensor >= max_value] = quant_max

        graph_module.recompile()

    def annotate(self, model: GraphModule) -> GraphModule:
        """
        Annotates GraphModule during prepare_pt2e.

        If a recipe is provided, it will be used to annotate the model.
        Otherwise, fallback to the default annotation flow.

        Args:
            model (GraphModule): The FX GraphModule to annotate.

        Returns:
            GraphModule: The annotated model.
        """
        if self._recipe:
            if self.block_size_map:
                logging.warning("block_size_map is ignored when a quant recipe is set.")
            self._recipe.annotate(model, self._rules_map)
        else:
            if self.default_quant_config.is_qat:
                # Conv+BN has to be claimed as one partition before the per-node
                # pass. PTQ is left alone: batchnorm is already folded into the
                # conv by the time it is quantized there.
                annotate_conv_bn_partitions(
                    model, self._get_quant_config, self.discard_nodes
                )
            self._annotate(model)
            self._annotate_custom_annotation(model)

        self._split_shared_biases(model)

        # This is the only place we have sufficient information for min-max ranges.
        # This has to be done before calibration since this affects scale/offset.
        self._replace_inf(model)

        return model

    def transform_for_annotation(self, model: GraphModule) -> GraphModule:
        """
        Applies QNN-specific transformation before annotation during prepare_pt2e.

        Args:
            model (GraphModule): The FX GraphModule to transform.

        Returns:
            GraphModule: The transformed model.
        """
        per_block_linears = self._get_per_block_linears(model)
        # HTP FullyConnected reads BLOCKWISE_EXPANSION block scales past their
        # documented size, which can corrupt the output (pytorch/executorch#23746),
        # so per-block linears are lowered as 1x1 conv2d instead. V68 does not
        # support per-block conv2d, so its linears stay FullyConnected.
        route_to_conv = (
            self.backend == QnnExecuTorchBackendType.kHtpBackend
            and self.soc_info.htp_info.htp_arch >= HtpArch.V69
        )
        model = get_qnn_pass_manager_cls(
            self.backend
        )().transform_for_annotation_pipeline(
            model,
            convert_linear_to_conv2d=self._convert_linear_to_conv2d,
            linear_node_names=set(per_block_linears) if route_to_conv else None,
        )

        self._converted_block_sizes = {}
        converted_strategies = {}
        for node in model.graph.nodes:
            linear_name = node.meta.get(QCOM_CONVERTED_LINEAR)
            if linear_name not in per_block_linears:
                continue
            block_size, strategy = per_block_linears[linear_name]
            block_size = tuple(block_size) + (1,) * (4 - len(block_size))
            self._converted_block_sizes[node.name] = block_size
            if strategy is not None:
                converted_strategies[node.name] = (strategy, block_size)
        if self._recipe:
            self._recipe.set_converted_block_strategies(converted_strategies)
        return model

    def _get_per_block_linears(self, model: GraphModule) -> Dict[str, Tuple]:
        """Map each per-block linear name to (block_size, recipe strategy or None)."""
        per_block_linears = {}
        for node in model.graph.nodes:
            if node.target != torch.ops.aten.linear.default:
                continue
            if self._recipe:
                if strategy := self._recipe.get_per_block_strategy(node):
                    per_block_linears[node.name] = (
                        strategy.extra_kwargs["block_size"],
                        strategy,
                    )
            elif node.name in self.block_size_map:
                per_block_linears[node.name] = (self.block_size_map[node.name], None)
        return per_block_linears

    def validate(self, model: GraphModule) -> None:
        # Validate: only for mapped nodes (qnn_op present); unmapped → skip validation
        for node in model.graph.nodes:
            if node.name in self.discard_nodes:
                continue

            normalized_constraints_list = self._get_normalized_quant_constraints(node)
            if normalized_constraints_list:
                valid = self._rules_map[node.target].validate_fn(
                    node, normalized_constraints_list, self.soc_info
                )
                if self.strict and not valid:
                    raise ValueError(
                        f"Validation failed for node {node.name} with target {node.target}"
                    )

    def _annotate(self, gm: GraphModule) -> None:
        """
        Annotates the nodes of the provided GraphModule in-place based on user defined quant configs during prepare_pt2e.

        For each node in the graph, nodes without quant config or those explicitly listed in `self.discard_nodes` are not annotated.
        """
        for node in gm.graph.nodes:
            if node.name in self.discard_nodes:
                continue

            quant_config = self._get_quant_config(node)
            if quant_config:
                self._rules_map[node.target].annotate_fn(node, quant_config)

    def _annotate_custom_annotation(self, gm: GraphModule) -> None:
        for annotation_func in self.custom_quant_annotations:
            annotation_func(gm)

    def _split_shared_biases(self, gm: GraphModule) -> None:
        """
        Give each conv and linear its own node for a bias that another one reads too.

        prepare_pt2e shares one observer between the readers of a node, but the scale
        of a derived bias follows the input of its own conv or linear.
        """
        biases = set()
        for node in gm.graph.nodes:
            if QCOM_QUANT_ANNOTATION_KEY not in node.meta:
                continue
            input_qspec_map = node.meta[QCOM_QUANT_ANNOTATION_KEY].input_qspec_map
            for arg, qspec in list(input_qspec_map.items()):
                if not isinstance(qspec, DerivedQuantizationSpec):
                    continue
                if arg.op == "get_attr" and arg in biases:
                    with gm.graph.inserting_before(node):
                        own_arg = gm.graph.node_copy(arg)
                    # convert_pt2e deletes the parameter when it folds the node.
                    own_arg.target = get_new_attr_name_with_prefix("_bias_")(gm)
                    setattr(gm, own_arg.target, attrgetter(arg.target)(gm))
                    node.replace_input_with(arg, own_arg)
                    input_qspec_map[own_arg] = input_qspec_map.pop(arg)
                biases.add(arg)

    def _get_quant_config(self, node: torch.fx.Node) -> Optional[QuantizationConfig]:
        """
        Select the quant config for a node based on priority.

        Priority order:
            1. Per-block quant config if block_size is set for node.
            2. Submodule-specific config if predicate matches.
            3. Per-channel config if op is in per-channel set.
            4. Default quant config if op is supported.

        Args:
            node (torch.fx.Node): The node to get quant config for.

        """
        op = node.target
        if isinstance(op, str):
            return
        config = self._get_submodule_qconfig(node)
        block_size = self._converted_block_sizes.get(
            node.name
        ) or self.block_size_map.get(node.name)
        if block_size:
            ch_axis = config.op_axis_dict.get(node.target, 0)
            assert (
                len(config.per_block_quant_config_list) > ch_axis
            ), f"Unsupported per block quantization axis: {ch_axis}, please increase the range of per_block_quant_config_list"
            config = config.per_block_quant_config_list[ch_axis]
            config.block_size = block_size
            return config

        if op in config.use_per_channel_weight_quant_ops:
            ch_axis = config.use_per_channel_weight_quant_ops[op]
            assert (
                len(config.per_channel_quant_config_list) > ch_axis
            ), f"Unsupported per channel quantization axis: {ch_axis}, please increase the range of per_channel_quant_config_list"
            return config.per_channel_quant_config_list[ch_axis]

        if op in self.quant_ops:
            return config.quant_config

        print(f"No quant config is implemented for op, {op}")

    def _get_normalized_quant_constraints(
        self, node: torch.fx.Node
    ) -> Optional[List[NormalizedConstraints]]:
        op = node.target
        if isinstance(op, str):
            return None

        normalized_constraints_list = None
        if (
            op in self.quant_ops
            and (qnn_op := self._rules_map.get(op).qnn_op)
            in self.backend_opinfo.get_all_supported_ops()
        ):
            normalized_constraints_list = self._constraint_cache.get(qnn_op)
            if normalized_constraints_list is None:
                normalized_constraints_list = constraints_loader(
                    self.backend_opinfo, qnn_op
                )
                self._constraint_cache.put(qnn_op, normalized_constraints_list)

        return normalized_constraints_list

    def _get_submodule_qconfig(self, node: torch.fx.Node):
        """
        Retrieves the `ModuleQConfig` for a given node by matching the first applicable callable function in the `submodule_qconfig_list`.
        You can add submodule-specific quant config using the `set_submodule_qconfig_list` method.

        Args:
            node (torch.fx.Node): The node for which to retrieve the quant config.

        Returns:
            ModuleQConfig: The matched submodule config, or the default config if no match is found.
        """
        for func, qconfig in self.submodule_qconfig_list:
            if func(node):
                return qconfig
        return self.default_quant_config

    def add_custom_quant_annotations(
        self, custom_quant_annotations: Sequence[Callable]
    ) -> None:
        """
        Add custom annotation functions to be applied during prepare_pt2e.

        Args:
            custom_quant_annotations (Sequence[Callable]): A sequence of functions that take a GraphModule and perform custom annotation.
        """
        self.custom_quant_annotations = custom_quant_annotations

    def add_discard_nodes(self, nodes: Sequence[str]) -> None:
        """
        Specifies node IDs to exclude from quantization.
        """
        self.discard_nodes = set(nodes)

    def add_discard_ops(self, ops: Sequence[OpOverload]) -> None:
        """
        Specifies OpOverloads to exclude from quantization.
        """
        for op in ops:
            self.quant_ops.remove(op)

    def get_supported_ops(self) -> Set[OpOverload]:
        """
        Returns the set of supported OpOverloads for quantization.

        Returns:
            Set[OpOverload]: Supported ops.
        """
        return self.supported_ops

    def set_block_size_map(self, block_size_map: Dict[str, Tuple]) -> None:
        """
        Set the mapping from node names to block sizes for per-block quantization.

        On HTP V69 and later, a linear in this map with an input of rank 2-4 is
        lowered as a 1x1 conv2d, and its block size is padded to 4D for the conv
        weight (e.g. (1, 32) -> (1, 32, 1, 1)). Other ranks stay linear.

        Args:
            block_size_map (Dict[str, Tuple]): Mapping from node name to block size.
        """
        self.block_size_map = block_size_map

    def set_convert_linear_to_conv2d(self, convert_linear_to_conv2d: bool) -> None:
        """
        Convert linear to conv2d during the annotation pipeline.

        If this is enabled, quant_recipe will need to target conv node instead of linear node.
        A per-block linear keeps its block size on the converted conv node.

        Args:
            convert_linear_to_conv2d (bool): True to convert during annotation.
        """
        self._convert_linear_to_conv2d = convert_linear_to_conv2d

    def set_default_quant_config(
        self,
        quant_dtype: QuantDtype,
        is_qat=False,
        is_conv_per_channel=False,
        is_linear_per_channel=False,
        is_embedding_per_channel=False,
        act_observer=None,
        act_symmetric=False,
        eps=None,
    ) -> None:
        """
        Set the default quant config for quantizer.

        Args:
            quant_dtype (QuantDtype): Specifies the quantized data type. By default, 8-bit activations and weights (8a8w) are used.
            is_qat (bool, optional): Enables Quantization-Aware Training (QAT) mode. Defaults to Post-Training Quantization (PTQ) mode.
            is_conv_per_channel (bool, optional): Enables per-channel quantization for convolution operations.
            is_linear_per_channel (bool, optional): Enables per-channel quantization for linear (fully connected) operations.
            is_embedding_per_channel (bool, optional): Enables per-channel quantization for embedding operations.
            act_observer (Optional[UniformQuantizationObserverBase], optional): Custom observer for activation quantization. If not specified, the default observer is determined by `QUANT_CONFIG_DICT`.
        """
        if quant_dtype == QuantDtype.use_16a16w and is_conv_per_channel:
            logging.warning(
                "use_16a16w with per-channel conv weights can be much less "
                "accurate than per-tensor; consider is_conv_per_channel=False "
                "(per_channel_conv=False in make_quantizer)."
            )
        self.default_quant_config = ModuleQConfig(
            quant_dtype,
            is_qat=is_qat,
            is_conv_per_channel=is_conv_per_channel,
            is_linear_per_channel=is_linear_per_channel,
            is_embedding_per_channel=is_embedding_per_channel,
            act_observer=act_observer,
            act_symmetric=act_symmetric,
            eps=eps,
        )

    def set_recipe(self, recipe):
        self._recipe = recipe
        self._recipe.initialize_default_strategy_ops(self.supported_ops)

    def set_submodule_qconfig_list(
        self, submodule_qconfig_list: List[Tuple[Callable, ModuleQConfig]]
    ) -> None:
        """
        Set specific quant config from a callback function.
        If a node fits more than one callback, only apply the first one.
        """
        self.submodule_qconfig_list = submodule_qconfig_list


def get_submodule_type_predicate(module_type_str):
    """
    An example of nn_module_stack
    {
        'L__self__': ('', 'executorch.backends.qualcomm.tests.models.SubModules'),
        'L__self___add': ('add', 'executorch.backends.qualcomm.tests.models.Add')
    }
    """

    def predicate(node):
        if nn_module_stack := node.meta.get("nn_module_stack"):
            for _, type_name in nn_module_stack.values():
                if module_type_str in type_name:
                    return True
        return False

    return predicate


def get_submodule_name_predicate(module_name_str):
    """
    An example of nn_module_stack
    {
        'L__self__': ('', 'executorch.backends.qualcomm.tests.models.SubModules'),
        'L__self___add': ('add', 'executorch.backends.qualcomm.tests.models.Add')
    }
    """

    def predicate(node):
        if nn_module_stack := node.meta.get("nn_module_stack"):
            for name in nn_module_stack.keys():
                if module_name_str in name:
                    return True
        return False

    return predicate
