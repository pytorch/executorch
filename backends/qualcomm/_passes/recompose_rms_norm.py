# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import logging
import math
import numbers
import operator

import torch
from executorch.backends.qualcomm._passes.utils import (
    copy_meta,
    find_patterns,
    get_runtime_inputs,
)
from executorch.backends.qualcomm.builders.node_visitor import (
    dq_ops,
    q_ops,
    QNN_TENSOR_TYPE_MAP,
)
from executorch.backends.qualcomm.builders.utils import is_parameter
from executorch.backends.qualcomm.partition.utils import get_backend_info
from executorch.backends.qualcomm.serialization.qc_schema import QcomChipset
from executorch.backends.qualcomm.utils.qnn_manager_lifecycle import get_soc_models
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.exir.passes import dead_code_elimination_pass
from executorch.exir.passes.constant_prop_pass import _nodes_written_in_place
from torch._functorch._aot_autograd.descriptors import (
    BufferAOTInput,
    ParamAOTInput,
    PlainAOTInput,
)
from torch._subclasses.fake_tensor import FakeTensor, maybe_get_fake_constant

logger = logging.getLogger(__name__)

# Export wraps lifted scalar tensor constants before they reach Tensor_Tensor ops.
SCALAR_WRAPPER_TARGETS = {
    exir_ops.edge.aten.alias_copy.default,
    exir_ops.edge.aten.detach.default,
    exir_ops.edge.aten.detach_.default,
    exir_ops.edge.aten.lift_fresh_copy.default,
    torch.ops.aten.alias_copy.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.detach_.default,
    torch.ops.aten.lift_fresh_copy.default,
}

VIEW_TARGETS = {
    exir_ops.edge.aten.view_copy.default,
    torch.ops.aten.view.default,
    torch.ops.aten.view_as.default,
    torch.ops.aten.view_copy.default,
}

# The float types of rms_norm that HTP refuses, by chip, each tried with QNN SDK 2.51.
# SM8350 refuses only a float32 one. The 8 others have no FP16 on HTP, for any op.
REFUSED_DTYPES = {
    QcomChipset.QCM6490: {torch.float16, torch.float32},
    QcomChipset.SAR2230P: {torch.float16, torch.float32},
    QcomChipset.SM7675: {torch.float16, torch.float32},
    QcomChipset.SM8350: {torch.float32},
    QcomChipset.SM8635: {torch.float16, torch.float32},
    QcomChipset.SSG2115P: {torch.float16, torch.float32},
    QcomChipset.SSG2125P: {torch.float16, torch.float32},
    QcomChipset.SW6100: {torch.float16, torch.float32},
    QcomChipset.SXR1230P: {torch.float16, torch.float32},
}


def _is_node(node):
    return isinstance(node, torch.fx.Node)


def _is_call(node):
    return _is_node(node) and node.op == "call_function"


def _is_get_attr(node):
    return _is_node(node) and node.op == "get_attr"


def _is_add(node):
    return _is_call(node) and node.target in [
        exir_ops.edge.aten.add.Tensor,
        exir_ops.edge.aten.add.Scalar,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.add.Scalar,
    ]


def _is_dq(node):
    return _is_call(node) and node.target in dq_ops


def _is_mean(node):
    return _is_call(node) and node.target in [
        exir_ops.edge.aten.mean.dim,
        torch.ops.aten.mean.dim,
    ]


def _is_mul(node):
    return _is_call(node) and node.target in [
        exir_ops.edge.aten.mul.Tensor,
        torch.ops.aten.mul.Tensor,
    ]


def _is_pow(node):
    return _is_call(node) and node.target in [
        exir_ops.edge.aten.pow.Tensor_Tensor,
        exir_ops.edge.aten.pow.Tensor_Scalar,
        torch.ops.aten.pow.Tensor_Tensor,
        torch.ops.aten.pow.Tensor_Scalar,
    ]


def _is_rsqrt(node):
    return _is_call(node) and node.target in [
        exir_ops.edge.aten.rsqrt.default,
        torch.ops.aten.rsqrt.default,
    ]


def _tensor_dtype(node):
    value = node.meta.get("val") if _is_node(node) else None
    return value.dtype if value is not None else None


def _get_scalar(value):
    while _is_node(value) and value.target in SCALAR_WRAPPER_TARGETS:
        value = value.args[0]
    if _is_node(value):
        value = maybe_get_fake_constant(value.meta.get("val"))
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.item()
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return value
    return None


def _writes_only_fresh_activations(node, buffer_names):
    """Recognize writes that cannot change a lifted scalar constant."""
    schema = node.target._schema
    for index, argument in enumerate(schema.arguments):
        if argument.alias_info is None or not argument.alias_info.is_write:
            continue
        value = (
            node.args[index]
            if index < len(node.args)
            else node.kwargs.get(argument.name)
        )
        if _is_node(value) and value.op == "placeholder" and value.name in buffer_names:
            continue
        if (
            not _is_call(value)
            or value.target in SCALAR_WRAPPER_TARGETS
            or not isinstance(value.target, (torch._ops.OpOverload, EdgeOpOverload))
        ):
            return False
        producer = value.target._schema
        tensor = value.meta.get("val")
        if (
            producer.is_mutable
            or len(producer.returns) != 1
            or producer.returns[0].alias_info is not None
            or not isinstance(tensor, FakeTensor)
            or maybe_get_fake_constant(tensor) is not None
        ):
            return False
    return True


class RecomposeRmsNorm(ExportPass):
    """
    Merge decomposed operators back to one super node.
    """

    def __init__(
        self,
        quantization_capture=False,
        edge_program=None,
        compiler_specs=None,
        skip_node_id_set=None,
        skip_node_op_set=None,
    ):
        super(RecomposeRmsNorm, self).__init__()
        self.skip_node_id_set = skip_node_id_set or set()
        self.skip_node_op_set = skip_node_op_set or set()
        self.compiler_specs = compiler_specs
        self.may_be_htp, self.htp_fp16, _ = get_backend_info(compiler_specs)
        self.skip_targets = [
            exir_ops.edge.aten.to.dtype,
            exir_ops.edge.aten._to_copy.default,
            exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
        ]
        self.rms_norm_target = exir_ops.edge.aten.rms_norm.default
        self.quantization_capture = quantization_capture
        self.edge_program = edge_program
        self.lifted_tensor_constants = {}
        self.allow_literal_scalars = False
        self.allow_buffer_scalars = False
        self.second_round = False
        self.written_values = set()
        self.written_buffer_targets = set()
        self.source_names = {}
        if edge_program is not None:
            specs = edge_program.graph_signature.input_specs
            self.source_names = {s.target: s.arg.name for s in specs if s.target}
            # FP export keeps lifted tensor literals in ExportedProgram.constants,
            # rather than attaching them to the placeholder's FakeTensor metadata.
            for (
                node_name,
                constant_name,
            ) in edge_program.graph_signature.inputs_to_lifted_tensor_constants.items():
                constant = edge_program.constants.get(constant_name)
                if constant is not None:
                    self.lifted_tensor_constants[node_name] = constant
        if quantization_capture:
            self.rms_norm_target = torch.ops.aten.rms_norm.default
            self.skip_targets = [
                torch.ops.aten.to.dtype,
                torch.ops.aten.to.device,
                torch.ops.aten.type_as.default,
            ]

    def _get_source_name(self, node):
        """The name in edge_program. to_edge can swap the names of 2 placeholders."""
        target = getattr(node.meta.get("desc"), "target", None)
        return self.source_names.get(target, node.name)

    def _get_rms_scalar(self, operand, *, exponent=False):
        while _is_node(operand) and operand.target in SCALAR_WRAPPER_TARGETS:
            operand = operand.args[0]
        if not _is_node(operand):
            return _get_scalar(operand)
        descriptor = operand.meta.get("desc")
        if (
            isinstance(descriptor, ParamAOTInput)
            or operand in self.written_values
            or (
                isinstance(descriptor, BufferAOTInput)
                and descriptor.target in self.written_buffer_targets
            )
        ):
            return None
        if operand.op == "placeholder" and self.edge_program is not None:
            signature = self.edge_program.graph_signature
            if (
                operand.name in signature.user_inputs
                or operand.name in signature.inputs_to_parameters
            ):
                return None
        if self.allow_literal_scalars or self.second_round:
            name = self._get_source_name(operand)
            scalar = _get_scalar(self.lifted_tensor_constants.get(name, operand))
            if scalar is not None:
                return scalar
        if not self.allow_buffer_scalars:
            return None
        return self._get_buffer_scalar(operand, exponent)

    def _get_buffer_scalar(self, operand, exponent):
        if operand.op == "placeholder" and self.edge_program is not None:
            target = self.edge_program.graph_signature.inputs_to_buffers.get(
                self._get_source_name(operand)
            )
            value = self.edge_program.state_dict.get(
                target, self.edge_program.constants.get(target)
            )
        elif operand.op == "get_attr":
            try:
                value = operand.graph.owning_module.get_buffer(operand.target)
            except AttributeError:
                return None
        else:
            return None
        if (
            isinstance(value, torch.Tensor)
            and value.dim() <= (1 if exponent else 0)
            and not value.requires_grad
        ):
            return _get_scalar(value)
        return None

    def _is_cast(self, node, dtype):
        """
        Whether the node is a cast that changes nothing but the dtype, to a
        dtype at least as wide as `dtype` and at most float32. A narrower cast
        rounds the values, which the rebuilt rms_norm in `dtype` would not do,
        and rms_norm computes in float32 at most.
        """
        if dtype is None or not _is_call(node) or node.target not in self.skip_targets:
            return False
        source, cast = node.args[0].meta["val"], node.meta["val"]
        return (
            torch.promote_types(cast.dtype, dtype) == cast.dtype
            and torch.promote_types(cast.dtype, torch.float32) == torch.float32
            and (cast.layout, cast.device, cast.dim_order())
            == (source.layout, source.device, source.dim_order())
        )

    def _strip_casts(self, node, dtype):
        while self._is_cast(node, dtype):
            node = node.args[0]
        return node

    def _is_last_dim_reduction(self, mean, input_node):
        input_val = input_node.meta.get("val")
        if input_val is None or input_val.dim() == 0:
            return False

        dim = mean.args[1] if len(mean.args) > 1 else mean.kwargs.get("dim")
        keepdim = (
            mean.args[2] if len(mean.args) > 2 else mean.kwargs.get("keepdim", False)
        )
        if isinstance(dim, int):
            dim = [dim]
        elif dim is None or dim == [] or dim == ():
            dim = range(input_val.dim())
        elif not isinstance(dim, (list, tuple)):
            return False
        return (
            len(dim) == 1
            and dim[0] in (-1, input_val.dim() - 1)
            and (keepdim is True or input_val.dim() == 1)
        )

    def _validate_rms_norm(self, pattern):
        last_mul, _, outer_mul, inverse_sqrt, add, mean, square = pattern
        if not (
            _is_rsqrt(inverse_sqrt)
            or (
                _is_pow(inverse_sqrt)
                and self._get_rms_scalar(inverse_sqrt.args[1], exponent=True) == -0.5
            )
        ):
            return None

        if _is_mul(square):
            dtype = _tensor_dtype(outer_mul)
            if len(square.args) != 2 or self._strip_casts(
                square.args[0], dtype
            ) is not self._strip_casts(square.args[1], dtype):
                return None
        elif not (
            _is_pow(square) and self._get_rms_scalar(square.args[1], exponent=True) == 2
        ):
            return None

        outer_inputs = [arg for arg in outer_mul.args if arg is not inverse_sqrt]
        dtype = _tensor_dtype(outer_mul)
        if len(outer_inputs) != 1 or self._strip_casts(
            outer_inputs[0], dtype
        ) is not self._strip_casts(square.args[0], dtype):
            return None

        if not self._is_last_dim_reduction(mean, square.args[0]):
            return None
        if any(
            _tensor_dtype(node) != _tensor_dtype(square.args[0])
            for node in (square, mean, add, inverse_sqrt)
        ):
            return None
        alpha = add.kwargs.get("alpha", add.args[2] if len(add.args) > 2 else 1)
        if alpha != 1:
            return None

        if len(add.args) < 2 or mean not in add.args[:2]:
            return None
        eps_arg = add.args[1] if add.args[0] is mean else add.args[0]
        eps = self._get_rms_scalar(eps_arg)
        if eps is None or not math.isfinite(eps) or eps < 0:
            return None
        return eps

    def _is_valid_rms_norm(self, pattern):
        return self._validate_rms_norm(pattern) is not None

    def _find_rms_norm_pattern(self, node, patterns):
        for matched_patterns in find_patterns(node, patterns):
            if matched_patterns is None:
                continue
            for candidate in matched_patterns:
                if len(candidate) == 5:
                    # Pad an unweighted match to the validator's seven-node layout:
                    # the normalized output fills the weight-mul slot, with no cast.
                    candidate = [candidate[0], None, *candidate]
                eps = self._validate_rms_norm(candidate)
                if eps is not None:
                    return candidate, eps
                logger.debug(
                    "Rejected RMS norm candidate %s: invalid normalization semantics",
                    candidate[0].name,
                )
        return None

    def _is_static_weight(self, node):
        if self.second_round:
            # A write to a buffer that the pass missed lasts into the next call. A
            # constant has the same descriptor as a buffer, so it is refused too.
            return isinstance(node.meta.get("desc"), ParamAOTInput)
        source = node.args[0] if _is_dq(node) else node
        if source in self.runtime_placeholders:
            return False
        return (
            _is_get_attr(source)
            or isinstance(source.meta.get("desc"), (ParamAOTInput, BufferAOTInput))
            or (
                self.edge_program is not None
                and is_parameter(source, self.edge_program)
            )
        )

    def _get_static_weight(self, node):
        if self._is_static_weight(node):
            return node
        if not _is_call(node) or node.target not in VIEW_TARGETS:
            return None

        source = node.args[0]
        source_val = source.meta.get("val") if _is_node(source) else None
        node_val = node.meta.get("val")
        if (
            source_val is None
            or node_val is None
            or not self._is_static_weight(source)
            or source_val.shape != node_val.shape
        ):
            return None
        return source

    def _get_rms_norm_weight(self, last_mul_node, outer_mul, input_node):
        for arg in last_mul_node.args:
            if arg is outer_mul or not _is_node(arg):
                continue
            weight = self._get_static_weight(arg)
            if weight is None:
                continue
            arg_val = weight.meta.get("val")
            input_val = input_node.meta.get("val")
            if (
                arg_val is not None
                and input_val is not None
                and len(arg_val.shape) == 1
                and isinstance(input_val.shape[-1], int)
                and list(arg_val.shape) == [input_val.shape[-1]]
            ):
                return weight
        return None

    def _is_skipped(self, input_node, output_node, gamma_node):
        """
        Whether the partitioner would skip rms_norm, or a node that rebuilding
        `output_node` on `input_node` removes: one that only feeds it.
        """
        if self.rms_norm_target.__name__ in self.skip_node_op_set:
            return True
        replaced, nodes = set(), [output_node]
        while nodes:
            node = nodes.pop()
            if (
                node in replaced
                or node in (input_node, gamma_node)
                or node.op != "call_function"
                or not (node is output_node or node.users.keys() <= replaced)
            ):
                continue
            if (
                node.name in self.skip_node_id_set
                or node.target.__name__ in self.skip_node_op_set
            ):
                return True
            replaced.add(node)
            nodes.extend(node.all_input_nodes)
        return False

    def _get_input(self, pattern, dtype, output_node, gamma_node=None):
        """
        The tensor to rebuild `output_node` on as an rms_norm in `dtype`, or
        None if there is none. rms_norm returns its input's dtype, so the input
        has to be in `dtype`. Unless the norm is about to be quantized, QNN also
        needs a type for it, and for HTP the norm must not be in a partition
        that reads only constants, which HTP drops. The pass cannot see the
        partitions, so it rebuilds only a norm whose input reads a runtime
        input: later passes that fold constants or move ops to CPU can then
        change its partition, but not leave it without a runtime value. And
        the partitioner must not skip a node the rebuild removes. These last
        two hold because rms_norm has no CPU kernel to fall back on. A norm
        left decomposed this way relies on ConstantFolding to compute it in
        float32: with ConstantFolding off, HTP float16 runs it in float16,
        which can overflow.
        """
        input_node = pattern[6].args[0]
        while self._is_cast(input_node, dtype) and (
            input_node.meta["val"].dtype != dtype
            or input_node.args[0].meta["val"].dtype == dtype
        ):
            input_node = input_node.args[0]
        if (
            input_node.meta["val"].dtype != dtype
            or input_node.meta["val"].shape != output_node.meta["val"].shape
            or (
                not self.quantization_capture
                and (
                    dtype not in QNN_TENSOR_TYPE_MAP
                    or (self.may_be_htp and output_node not in self.reads_runtime_input)
                )
            )
            or self._is_skipped(input_node, output_node, gamma_node)
        ):
            return None
        return input_node

    def _find_nodes_reading_runtime_inputs(self, graph):
        # A captured graph may come without the program, and then every
        # placeholder counts.
        runtime_inputs = (
            None if self.edge_program is None else get_runtime_inputs(self.edge_program)
        )
        self.runtime_placeholders = {
            node
            for node in graph.nodes
            if node.op == "placeholder"
            and (
                runtime_inputs is None
                or self._get_source_name(node) in runtime_inputs
                or isinstance(node.meta.get("desc"), PlainAOTInput)
            )
        }
        self.reads_runtime_input = set()
        for node in graph.nodes:
            if (
                node in self.runtime_placeholders
                or not self.reads_runtime_input.isdisjoint(node.all_input_nodes)
            ):
                self.reads_runtime_input.add(node)

    def _get_norm_input(self, pattern, gamma_node):
        last_mul_node = pattern[0]
        dtype = last_mul_node.meta["val"].dtype
        # The "*" in the patterns can match any op, but only casts may sit
        # between the normalization and the weight.
        if not any(
            self._strip_casts(arg, dtype) is pattern[2] for arg in last_mul_node.args
        ):
            return None
        return self._get_input(pattern, dtype, last_mul_node, gamma_node)

    def call(self, graph_module: torch.fx.GraphModule):
        assert (
            self.quantization_capture or self.edge_program is not None
        ), "RecomposeRmsNorm needs edge_program to tell a weight from an input."
        graph = graph_module.graph
        graph.eliminate_dead_code()
        self._find_nodes_reading_runtime_inputs(graph)
        graphs = (
            (graph,) if self.edge_program is None else (graph, self.edge_program.graph)
        )
        # A write can change a scalar through an alias. Keep checking the
        # original graph too, but allow writes to fresh activation results
        # (e.g. Gemma's final hidden_states *= layer_scalar).
        buffer_names = (
            self.edge_program.graph_signature.inputs_to_buffers
            if self.edge_program is not None
            else {}
        )
        self.written_values = set().union(
            *(
                _nodes_written_in_place(source_graph.owning_module)
                for source_graph in graphs
            )
        )
        self.written_buffer_targets = {
            buffer_names[node.name]
            for node in self.written_values
            if node.name in buffer_names
        }
        self.allow_literal_scalars = all(
            node.target in SCALAR_WRAPPER_TARGETS
            or node.target is operator.getitem
            or (
                isinstance(node.target, (torch._ops.OpOverload, EdgeOpOverload))
                and (
                    not node.target._schema.is_mutable
                    or _writes_only_fresh_activations(node, buffer_names)
                )
            )
            for source_graph in graphs
            for node in source_graph.nodes
            if node.op not in {"placeholder", "get_attr", "output"}
        )
        self.allow_buffer_scalars = (
            self.allow_literal_scalars
            and not (
                self.edge_program is not None
                and self.edge_program.graph_signature.buffers_to_mutate
            )
            and all(
                _writes_only_fresh_activations(node, {})
                for source_graph in graphs
                for node in source_graph.nodes
                if node.op == "call_function"
                and isinstance(node.target, (torch._ops.OpOverload, EdgeOpOverload))
                and node.target._schema.is_mutable
                and node.target not in SCALAR_WRAPPER_TARGETS
            )
        )
        # Without specs, the chip is not known. QNN refuses a norm of which only a part
        # is quantized, and builders such as op_index_put can quantize a part later.
        two_rounds = self.compiler_specs is not None and not any(
            node.target in q_ops or node.target in dq_ops for node in graph.nodes
        )
        refused_dtypes = ()
        if two_rounds and self.may_be_htp:
            chips = get_soc_models(self.compiler_specs)
            if len(chips) == 1:
                refused_dtypes = REFUSED_DTYPES.get(*chips, ())
            else:
                # The table would keep the norms of the other chips separate too, and
                # with online_prepare, SM8350's program does not load with a float32
                # norm from the second round.
                two_rounds = chips.isdisjoint(REFUSED_DTYPES)

        # Root Mean Square normalization math equivalent implementation
        patterns = [
            # transformers.models.qwen2.modeling_qwen2.Qwen2RMSNorm and
            # transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm
            [_is_mul, "*", _is_mul, _is_rsqrt, _is_add, _is_mean, _is_pow],
            # executorch.examples.models.llama.norm.RMSNorm
            [_is_mul, "*", _is_mul, _is_rsqrt, _is_add, _is_mean, _is_mul],
            # transformers.models.gemma4.modeling_gemma4.Gemma4RMSNorm
            [_is_mul, "*", _is_mul, _is_pow, _is_add, _is_mean, _is_pow],
        ]

        candidates = (
            (second_round, node, match_patterns)
            # After to_edge, every write is a new value, so the second round trusts
            # literals. It refuses a weight in a buffer and a batch of matrices, which
            # the first round can take, so it comes second.
            for second_round in ((False, True) if two_rounds else (False,))
            for match_patterns in (patterns, [pattern[2:] for pattern in patterns])
            for node in graph.nodes
        )
        for second_round, node, match_patterns in candidates:
            if not _is_mul(node) or "val" not in node.meta:
                continue

            self.second_round = second_round
            match = self._find_rms_norm_pattern(node, match_patterns)
            if match is None:
                continue
            rms_norm_pattern, eps = match

            last_mul_node = rms_norm_pattern[0]
            gamma_node = (
                None
                if last_mul_node is rms_norm_pattern[2]
                else self._get_rms_norm_weight(
                    last_mul_node, rms_norm_pattern[2], rms_norm_pattern[6].args[0]
                )
            )
            input_node = (
                self._get_norm_input(rms_norm_pattern, gamma_node)
                if gamma_node is not None
                else None
            )
            dtype = _tensor_dtype(rms_norm_pattern[2])
            if (
                input_node is None
                and self.htp_fp16
                and dtype == torch.float32
                and not rms_norm_pattern[2].meta.get("qnn_recomposed_rms_norm")
            ):
                # Preserve float32 accumulation when the weight or output cast
                # prevents rebuilding the entire norm for HTP float16.
                output_node, gamma_node = rms_norm_pattern[2], None
                input_node = self._get_input(rms_norm_pattern, dtype, output_node)
            else:
                output_node = last_mul_node
            if input_node is None or input_node.meta["val"].dtype in refused_dtypes:
                continue
            input_shape = list(input_node.meta["val"].shape)
            if not 0 < len(input_shape) <= 4 or not all(
                isinstance(dim, int) for dim in input_shape
            ):
                continue
            # TODO: remove once QNN's RmsNorm is right for batches of matrices (#27305).
            if second_round and math.prod(input_shape[:-2]) != 1:
                continue

            if gamma_node is not None:
                # Shared normalization values remain covered on subsequent runs.
                rms_norm_pattern[2].meta["qnn_recomposed_rms_norm"] = True

            with graph.inserting_before(output_node):
                rms_node = graph.create_node(
                    "call_function",
                    self.rms_norm_target,
                    (input_node, input_shape[-1:], gamma_node, eps),
                )
            output_node.replace_all_uses_with(rms_node)
            rms_node.meta = copy_meta(output_node.meta)
            graph.eliminate_dead_code()

        dead_code_elimination_pass(graph_module)
        return PassResult(graph_module, True)
