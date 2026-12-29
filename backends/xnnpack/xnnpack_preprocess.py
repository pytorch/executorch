# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from dataclasses import dataclass, replace
from typing import Dict, final, List, Tuple

import torch

from executorch.backends.xnnpack._passes import XNNPACKPassManager
from executorch.backends.xnnpack._passes.channels_last_tagged_reshape_pass import (
    ChannelsLastTaggedReshapePass,
)
from executorch.backends.xnnpack._passes.convert_to_linear import ConvertToLinearPass
from executorch.backends.xnnpack._passes.fold_computed_params import (
    FoldComputedParamsPass,
)
from executorch.backends.xnnpack.operators.node_visitor import (
    ConstantIds,
    get_node_visitors,
)

from executorch.backends.xnnpack.serialization.xnnpack_graph_schema import (
    ConstantDataOffset,
    PerTensorQuant,
    PerTokenDynamicQuant,
    XNNConv2d,
    XNNConvert,
    XNNGraph,
    XNNQuantizedTensorValue,
    XNNStaticTranspose,
    XNode,
    XValue,
)
from executorch.backends.xnnpack.serialization.xnnpack_graph_serialize import (
    serialize_xnnpack_binary,
)
from executorch.backends.xnnpack.utils.configs import get_xnnpack_edge_compile_config
from executorch.backends.xnnpack.utils.utils import is_param_node

from executorch.backends.xnnpack.utils.xnnpack_constants import (
    XNN_INVALID_VALUE_ID,
    XNN_VALUE_FLAG_EXTERNAL_INPUT,
    XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
)
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir.backend.backend_details import (
    BackendDetails,
    CompileSpec,
    PreprocessResult,
)

from executorch.exir.tensor import dim_order_from_stride
from executorch.exir.verification.verifier import EXIREdgeDialectVerifier
from torch.export.exported_program import ExportedProgram

DEFAULT_DEBUG_HANDLE = 65535

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)


@dataclass
class ExternalMeta:
    external_id: int
    io_type: int


def generate_node_to_external_map(
    exported_program: ExportedProgram,
    edge_graph_module: torch.fx.GraphModule,
) -> Dict[torch.fx.Node, ExternalMeta]:
    node_to_external_map = {}
    for node in edge_graph_module.graph.nodes:
        # The order in which we visit the placeholder node is same as the *args
        # order for the forward(*args) signature for this gm. Using the order of
        # the nodes as external_id to extract the right arg from *args at runtime
        #
        # Removing parameters/buffers since they will disappear from the signature
        # at runtime
        if node.op == "placeholder" and not is_param_node(exported_program, node):
            node_to_external_map[node] = ExternalMeta(
                external_id=len(node_to_external_map),
                io_type=XNN_VALUE_FLAG_EXTERNAL_INPUT,
            )
    for node in edge_graph_module.graph.nodes:
        if node.op == "output":
            for output_nodes in node.args:
                for output_node in output_nodes:
                    if output_node in node_to_external_map:
                        if (
                            node_to_external_map[output_node].io_type
                            == XNN_VALUE_FLAG_EXTERNAL_OUTPUT
                        ):
                            raise RuntimeError(
                                f"Output node '{output_node}' appears in multiple XNNPACK output slots. "
                                "Check whether a delegate pass folded a copy that kept the outputs distinct."
                            )
                        raise RuntimeError(
                            f"Output node '{output_node}' is already in the inputs. "
                            "This is likely due to pass through arguments, which are not supported in XNNPACK Delegate."
                        )
                    node_to_external_map[output_node] = ExternalMeta(
                        external_id=len(node_to_external_map),
                        io_type=XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                    )
    return node_to_external_map


def get_external_dim_orders(
    exported_program: ExportedProgram,
) -> List[Tuple[int, ...]]:
    """
    The dim order the runtime gives each external, in external id order (inputs,
    then outputs). Read before the XNNPACK passes, which can change an output's
    layout, and from strides like the emitter. NHWC externals are left to
    ChannelsLastTaggedReshapePass, so they get the default order here.
    """
    graph = exported_program.graph_module.graph
    nodes = [
        node
        for node in graph.nodes
        if node.op == "placeholder" and not is_param_node(exported_program, node)
    ]
    nodes += list(graph.output_node().args[0])
    dim_orders = []
    for node in nodes:
        val = node.meta.get("val", None)
        if val is None:
            raise RuntimeError(f"XNNPACK external {node} has no value")
        if not isinstance(val, torch.Tensor):
            # Symbolic sizes have no layout.
            dim_orders.append(())
        elif ChannelsLastTaggedReshapePass.is_nhwc_tensor(val):
            dim_orders.append(tuple(range(val.dim())))
        else:
            dim_orders.append(
                tuple(int(d) for d in dim_order_from_stride(val.stride(), val.shape))
            )
    return dim_orders


def _split_shared_dynamic_conv_inputs(graph: XNNGraph) -> None:
    """Keep per-image and per-pixel quantization on separate internal values."""
    # xnn_define_convolution_2d lowers eligible 1x1 convolutions to fully
    # connected and changes the input's num_nonbatch_dims from 3 to 1 in place.
    # Use the final padding and stride, after all layout and fusion passes.
    pointwise: Dict[int, List[XNNConv2d]] = {}
    spatial = set()
    for node in graph.xnodes:
        conv = node.xnode_union
        if not isinstance(conv, XNNConv2d):
            continue
        value = graph.xvalues[conv.input1_id].xvalue_union
        if not isinstance(value, XNNQuantizedTensorValue) or not isinstance(
            value.quant_params, PerTokenDynamicQuant
        ):
            continue
        if (
            conv.groups == 1
            and conv.kernel_height == conv.kernel_width == 1
            and conv.subsampling_height == conv.subsampling_width == 1
            and conv.padding_top == conv.padding_bottom == 0
            and conv.padding_left == conv.padding_right == 0
            and conv.group_input_channels + conv.group_output_channels > 2
        ):
            pointwise.setdefault(conv.input1_id, []).append(conv)
        else:
            spatial.add(conv.input1_id)

    shared = spatial.intersection(pointwise)
    if not shared:
        return

    # Duplicate the conversion, not its floating-point source. All pointwise
    # consumers of the same input can reuse the new value in either branch order.
    nodes = []
    for node in graph.xnodes:
        nodes.append(node)
        convert = node.xnode_union
        if not isinstance(convert, XNNConvert) or convert.output_id not in shared:
            continue
        value = graph.xvalues[convert.output_id].xvalue_union
        assert isinstance(value, XNNQuantizedTensorValue)
        new_id = len(graph.xvalues)
        graph.xvalues.append(
            XValue(
                XNNQuantizedTensorValue(
                    tensor_value=replace(value.tensor_value, id_out=new_id),
                    quant_params=PerTokenDynamicQuant(num_nonbatch_dims=1),
                )
            )
        )
        nodes.append(replace(node, xnode_union=replace(convert, output_id=new_id)))
        for conv in pointwise[convert.output_id]:
            conv.input1_id = new_id
    graph.xnodes = nodes


def define_externals_in_memory_order(
    xnn_graph: XNNGraph, dim_orders: List[Tuple[int, ...]]
) -> None:
    """
    XNNExecutor shapes external tensors in dim order, so declare the ones whose
    dim order is not the default in memory order, transposed to and from the
    logical layout the graph is built in.
    """
    prologue, epilogue = [], []
    for xvalue in list(xnn_graph.xvalues):
        union = xvalue.xvalue_union
        quantized = isinstance(union, XNNQuantizedTensorValue)
        logical = union.tensor_value if quantized else union
        is_input = logical.flags & XNN_VALUE_FLAG_EXTERNAL_INPUT
        if not is_input and not logical.flags & XNN_VALUE_FLAG_EXTERNAL_OUTPUT:
            continue
        dim_order = dim_orders[logical.external_id]
        if dim_order == tuple(range(len(dim_order))):
            continue

        # Memory dim j is logical dim dim_order[j].
        memory_id = len(xnn_graph.xvalues)
        memory = replace(
            logical, dims=[logical.dims[d] for d in dim_order], id_out=memory_id
        )
        if quantized:
            # Activations are quantized per tensor, so the transpose keeps the
            # quant params as they are.
            if not isinstance(union.quant_params, PerTensorQuant):
                raise RuntimeError(
                    f"XNNPACK external {logical.external_id} with dim order "
                    f"{dim_order} must be quantized per tensor"
                )
            memory = XNNQuantizedTensorValue(
                tensor_value=memory, quant_params=union.quant_params
            )
        xnn_graph.xvalues.append(XValue(xvalue_union=memory))
        logical.external_id = XNN_INVALID_VALUE_ID
        logical.flags = 0

        if is_input:
            perm = [dim_order.index(i) for i in range(len(dim_order))]
            input_id, output_id, nodes = memory_id, logical.id_out, prologue
        else:
            perm = list(dim_order)
            input_id, output_id, nodes = logical.id_out, memory_id, epilogue
        transpose = XNNStaticTranspose(
            num_dims=len(dim_order),
            perm=perm,
            input_id=input_id,
            output_id=output_id,
            flags=0,
        )
        nodes.append(XNode(xnode_union=transpose, debug_handle=DEFAULT_DEBUG_HANDLE))
    xnn_graph.xnodes = prologue + xnn_graph.xnodes + epilogue


@final
class XnnpackBackend(BackendDetails):
    @staticmethod
    def preprocess(
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
    ) -> PreprocessResult:
        named_data_store = NamedDataStore()
        xnnpack_edge_compile_config = get_xnnpack_edge_compile_config()

        # Need to wrap EP here because xnnpack does addmm to linear
        # transforms. This makes resulting graph not aten compliant
        # as aten.linear is not a core aten op.
        # Ideal fix would be to have XNNPACK verifier that bypass
        # most checks but the base Verifier itself has some strict changes
        # and to bypass those, we would basically copy what EdgeDialectVerifier
        # does. So for now instead of copy pasting that, just instantiate
        # EdgeDialectVerifier, but disable it.
        # TODO (task link) to implement NullVerifier or something similar
        ep = ExportedProgram(
            root=edge_program.graph_module,
            graph=edge_program.graph,
            graph_signature=edge_program.graph_signature,
            state_dict=edge_program.state_dict,
            range_constraints=edge_program.range_constraints,
            module_call_graph=edge_program.module_call_graph,
            example_inputs=edge_program.example_inputs,
            constants=edge_program.constants,
            verifiers=[
                EXIREdgeDialectVerifier(
                    edge_compile_config=xnnpack_edge_compile_config, class_only=True
                )
            ],
        )

        passes = []
        for spec in compile_specs:
            if spec.key == "dqlinear_partitioner":
                passes.append(ConvertToLinearPass)

        # The partitioner accepts computed GEMM weights only because this pass folds them.
        passes = [FoldComputedParamsPass, *passes] if len(passes) > 0 else None
        external_dim_orders = get_external_dim_orders(ep)
        # XNNPACK Delegate Specific Passes
        ep = XNNPACKPassManager(ep, passes=passes).transform()
        graph_module = ep.graph_module

        node_to_external_map = generate_node_to_external_map(ep, graph_module)
        assert len(external_dim_orders) == len(node_to_external_map), (
            f"{len(external_dim_orders)} externals before the XNNPACK passes, "
            f"{len(node_to_external_map)} after"
        )

        # TODO retrace the graph module to lift the new params may have
        # been added to the graph in passes

        vals_to_ids = {}
        constant_ids: ConstantIds = {}
        xnnpack_graph = XNNGraph(
            version="0",
            xnodes=[],
            xvalues=[],
            num_externs=len(node_to_external_map),
            input_ids=[],
            output_ids=[],
            constant_data=[ConstantDataOffset(0, 0)],
        )

        constant_data_bytes = bytearray()
        node_visitors = get_node_visitors(
            ep, node_to_external_map, named_data_store, constant_ids=constant_ids
        )

        for node in graph_module.graph.nodes:
            if node.op == "call_function":
                logger.info(f"Visiting: {node}, {node.target.__name__}")
                if node.target.__name__ in node_visitors:
                    node_visitors[node.target.__name__].define_node(
                        node,
                        xnnpack_graph,
                        vals_to_ids,
                        node.meta.get("debug_handle", DEFAULT_DEBUG_HANDLE),
                    )
                else:
                    raise RuntimeError(
                        f"For {node}, {node.op}:{node.target.__name__} is not supported in XNNPACK Delegate"
                    )
            elif node.op in [
                "get_attr",
                "placeholder",
                "output",
            ]:
                continue
            else:
                raise RuntimeError(f"{node.op} is not supported in XNNPACK")

        _split_shared_dynamic_conv_inputs(xnnpack_graph)
        define_externals_in_memory_order(xnnpack_graph, external_dim_orders)
        return PreprocessResult(
            processed_bytes=serialize_xnnpack_binary(
                xnnpack_graph, constant_data_bytes
            ),
            debug_handle_map={},
            data_store_output=named_data_store.get_named_data_store_output(),
        )
