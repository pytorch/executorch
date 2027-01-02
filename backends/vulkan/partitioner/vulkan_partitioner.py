# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from typing import (
    Any,
    Callable,
    Dict,
    final,
    Iterable,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
)

import executorch.backends.vulkan.patterns as vk_patterns
import executorch.backends.vulkan.utils as utils

import torch

from executorch.backends.transforms.fuse_view_copy import FuseViewCopyTransform
from executorch.backends.vulkan._passes import RemoveRedundantOpsTransform
from executorch.backends.vulkan._passes.remove_asserts import RemoveAssertsTransform
from executorch.backends.vulkan.op_registry import (
    get_op_features,
    has_impl,
    OpFeatures,
    OpKey,
    unwrap_identity_repeat,
    vulkan_supported_ops,
)

from executorch.backends.vulkan.patterns import PatternMatch

from executorch.backends.vulkan.serialization.vulkan_graph_schema import (
    VkMemoryLayout,
    VkStorageType,
)
from executorch.backends.vulkan.vulkan_preprocess import VulkanBackend

from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.backend.partitioner import (
    DelegationSpec,
    Partitioner,
    PartitionResult,
)
from executorch.exir.backend.utils import tag_constant_data, tag_mutated_buffer
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.passes.replace_aten_with_edge_pass import aten_to_edge

from torch._subclasses.fake_tensor import maybe_get_fake_constant
from torch.export.exported_program import ExportedProgram

from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner, Partition
from torch.fx.passes.operator_support import OperatorSupportBase
from torch.utils._pytree import tree_leaves

# pyre-ignore
ops_not_to_decompose = [
    # Activation ops with native Vulkan shaders that PyTorch's default
    # decomposition table would otherwise decompose into primitive ops.
    # The decomposed paths produce NaN/Inf on some GPUs (e.g. PowerVR)
    # due to constant tensor loading issues in the decomposed graph.
    torch.ops.aten.hardsigmoid.default,
    torch.ops.aten.hardswish.default,
    torch.ops.aten.upsample_nearest2d.vec,
    torch.ops.aten.pixel_shuffle.default,
]

logger: logging.Logger = logging.getLogger("")
logger.setLevel(logging.INFO)


def reads_tensor_data(node: torch.fx.Node) -> bool:
    """Whether the data of an input, parameter, buffer or constant tensor, other
    than a scalar constant, reaches `node`.

    Then its partition has a tensor input that is not a scalar constant, and
    partition() does not drop it. Otherwise that depends on the other nodes of
    the partition, which are not known yet, so an op on generated data, e.g.
    torch.full or torch.randn, gives False even where it would be delegated. The
    walk follows tensor values only, because a partition can also start at a
    symbolic int, which is not a tensor input.
    """
    stack, seen = [node], {node}
    while stack:
        for arg in stack.pop().all_input_nodes:
            # A tuple can hold tensors next to other values, e.g. from torch.cond.
            if arg in seen or not any(
                isinstance(value, torch.Tensor)
                for value in tree_leaves(arg.meta.get("val"))
            ):
                continue
            seen.add(arg)
            if arg.op == "call_function":
                stack.append(arg)
            elif maybe_get_fake_constant(arg.meta["val"]) is None:
                return True
    return False


class VulkanSupportedOperators(OperatorSupportBase):
    def __init__(
        self,
        texture_limits: utils.ImageExtents,
        buffer_limit: int,
        require_dynamic_shape: bool = False,
        skip_bool_tensors: bool = False,
        operator_blocklist: Optional[Set[OpKey]] = None,
        operator_allowlist: Optional[Set[OpKey]] = None,
        fusable_subgraphs: Optional[List[PatternMatch]] = None,
        nn_module_blocklist: Optional[Set[str]] = None,
        nn_module_allowlist: Optional[Set[str]] = None,
        downcast_64_bit: bool = True,
        constant_nodes: Optional[Set[torch.fx.Node]] = None,
        op_features_overrides: Optional[Dict[OpKey, OpFeatures]] = None,
        unsupported_dtypes: Optional[Set[torch.dtype]] = None,
    ) -> None:
        super().__init__()
        # Backends that consume the Vulkan serialization but implement less of an
        # op than the Vulkan registry advertises supply their own features here.
        self.op_features_overrides: Dict[OpKey, OpFeatures] = (
            op_features_overrides if op_features_overrides is not None else {}
        )
        self.texture_limits: utils.ImageExtents = texture_limits
        self.buffer_limit = buffer_limit
        self.require_dynamic_shapes = require_dynamic_shape
        self.skip_bool_tensors = skip_bool_tensors
        self.downcast_64_bit = downcast_64_bit
        self.constant_nodes: Set[torch.fx.Node] = (
            constant_nodes if constant_nodes is not None else set()
        )
        # Backends that consume the Vulkan serialization but cannot take some
        # dtypes at all supply them here; no node with such a tensor is
        # partitioned.
        self.unsupported_dtypes: Set[torch.dtype] = set(unsupported_dtypes or ())
        self.operator_blocklist: Set[OpKey] = (
            operator_blocklist if operator_blocklist is not None else set()
        )
        self.operator_allowlist = operator_allowlist
        self.fusable_subgraphs: List[PatternMatch] = (
            fusable_subgraphs if fusable_subgraphs is not None else []
        )
        # Create a set of all nodes that are part of fusable subgraphs for quick lookup
        self.fusable_nodes: Set[torch.fx.Node] = set()
        self.unsupported_fusable_nodes: Set[torch.fx.Node] = set()
        for match in self.fusable_subgraphs:
            # Fused ops that prepack an input only fuse when it is a constant.
            if any(
                node not in self.constant_nodes
                for node in getattr(match, "required_constant_nodes", ())
            ):
                continue
            nodes = {
                node for node in match.all_nodes if isinstance(node, torch.fx.Node)
            }
            self.fusable_nodes.update(nodes)
            inputs = {arg for node in nodes for arg in node.all_input_nodes}
            if self.unsupported_dtypes and any(
                isinstance(value, torch.Tensor)
                and value.dtype in self.unsupported_dtypes
                for node in nodes | inputs
                for value in tree_leaves(node.meta.get("val"))
            ):
                # Keep the whole pattern outside Vulkan instead of splitting a fusion.
                self.unsupported_fusable_nodes.update(nodes)
                continue
            if not downcast_64_bit and any(
                isinstance(value, torch.Tensor)
                and value.dtype in (torch.int64, torch.float64)
                for node in (nodes | inputs) - (constant_nodes or set())
                for value in tree_leaves(node.meta.get("val"))
            ):
                # Keep the whole pattern outside Vulkan instead of splitting a fusion.
                # Constant quantization parameters may disappear during fusion.
                self.unsupported_fusable_nodes.update(nodes)

        self.nn_module_blocklist = nn_module_blocklist
        self.nn_module_allowlist = nn_module_allowlist
        self._node_support: Dict[torch.fx.Node, bool] = {}

    def op_node_is_compatible(  # noqa: C901: Function is too complex
        self, node: torch.fx.Node, features: Optional[OpFeatures] = None
    ) -> Tuple[bool, str]:
        """
        Check if a given node is compatible with the Vulkan delegate's implementation
        of the operator called by the node. Each tensor argument participating in the
        operator call must be able to be represented with a (storage type, memory layout)
        combination that is supported by the operator implementation.
        """
        target = node.target
        # Account for custom operators
        if (
            node.target == torch.ops.higher_order.auto_functionalized
            or node.target == torch.ops.higher_order.auto_functionalized_v2
        ):
            first_arg = node.args[0]
            assert isinstance(first_arg, torch._ops.OpOverload)
            target = first_arg.name()

        # Operator allow list is only used for torch ops
        if (
            utils.is_torch_op_node(node)
            and (self.operator_allowlist is not None)
            and (target not in self.operator_allowlist)
        ):
            return False, "op is not in allowlist"

        if target in self.operator_blocklist:
            return False, "op is in blocklist"

        # Extract the features for the node's operator, if no override was provided
        if features is None:
            if not has_impl(target):
                return False, "no operator implementation"
            features = get_op_features(target)

        # bool tensors are internally represented with int8 buffers, which may not be
        # supported by some GPUs. Therefore, provide the option to skip these tensors.
        if self.skip_bool_tensors and utils.op_contains_bool_tensor(node):
            return False, f"op {utils.node_io_str(node)} contains bool tensor"

        # Get the possible tensor representations for each tensor participating in the
        # this operator. Then check that all tensors are representable as either a
        # buffer or texture.
        op_repsets: utils.OpRepSets = features.make_op_repsets(
            node, self.texture_limits
        )

        if op_repsets.any_is_empty():
            return (
                False,
                f"no valid representations for op {utils.node_io_str(node)}",
            )

        return True, "Op is compatible"

    def node_is_compatible(
        self, node: torch.fx.Node, features: Optional[OpFeatures] = None
    ) -> Tuple[bool, str]:
        if utils.is_tensor_node(node):
            return self.op_node_is_compatible(node, features=features)
        # For non-tensor nodes, just check if the op is registered
        elif hasattr(node, "target"):
            return node.target in vulkan_supported_ops, "Op is compatible"

        return False, f"Unsupported node type: {node.format_node()}"

    def is_linear_permute(self, node: torch.fx.Node) -> Tuple[bool, bool]:
        """
        Detect if a node is a permute/transpose that precedes a call to a `mm` or
        `addmm` operator. This node can be fused with the `mm` or `addmm` to produce a
        `linear` operator.

        This function returns two bool values:
        1. The first indicates if this node can be fused into a linear node
        2. The second indicates if the overall linear op can be executed with Vulkan

        The node will be partitioned only if both are true.
        """
        if node.target not in [
            exir_ops.edge.aten.t_copy.default,
            exir_ops.edge.aten.permute_copy.default,
        ]:
            return False, False

        if len(node.users) != 1:
            return False, False

        first_user = list(node.users.keys())[0]
        if first_user.target in [
            exir_ops.edge.aten.mm.default,
            exir_ops.edge.aten.addmm.default,
        ]:
            # Only mark this node if the target linear op is valid
            if self.node_is_compatible(first_user)[0]:
                return True, True
            else:
                return True, False

        return False, False

    def log_skip(self, node: torch.fx.Node, reason: str) -> None:
        if node.op == "call_function":
            logger.info(
                f"[Vulkan Partitioner] Due to [{reason}], skipping {utils.node_io_str(node)}"
            )

    def reject(self, node: torch.fx.Node, reason: str) -> None:
        """Mark node as unsupported from now on, overriding its support check."""
        self.log_skip(node, reason)
        self._node_support[node] = False

    def reject_runtime_limits(self, graph: torch.fx.Graph) -> None:
        """Reject the nodes that the Vulkan runtime cannot run or return."""
        is_supported = self._is_node_supported
        redundant = RemoveRedundantOpsTransform()
        fusion = FuseViewCopyTransform
        fusable_ops = {fusion.VIEW_OP, *fusion.UNARY_ELEMENTWISE_OPS}
        # The runtime holds at most 8 dims. A larger tensor must have 1 user, and the
        # backend must drop or fuse the nodes around it, such as 2 views around a cast
        large = [n for n in graph.nodes if (utils.ndim_of(n) or 0) > 8]
        # Forward and back, because all nodes of a chain must be rejected if one is
        for node in large + large[::-1]:
            link = [node, *node.users]
            if len(link) > 2 or not all(
                is_supported(n)
                and n not in self.fusable_nodes
                and (n.target in fusable_ops or redundant._should_remove(n))
                for n in link
            ):
                for n in filter(is_supported, link):
                    self.reject(n, "tensor has too many dims")
        conv = exir_ops.edge.aten.convolution.default
        for node in graph.find_nodes(op="call_function", target=conv):
            # The shaders for transposed and 1x1 float convolutions ignore groups
            _, weight, *_, transposed, _, groups = node.args
            if is_supported(node) and groups != 1 and not utils.is_dequant_node(weight):
                size = weight.meta["val"].shape
                if transposed or (size[2:].numel() == 1 and size != (groups, 1, 1, 1)):
                    self.reject(node, "the shader ignores groups")
        # Same-shape copies of constants that no Vulkan op reads go to the CPU: the
        # backend cannot change the dim order, set a state, or return a padded constant
        copies = {n: n.meta["val"] for n in self.constant_nodes if "val" in n.meta}
        for node in graph.nodes:
            if node.target in redundant.redundant_ops and is_supported(node):
                val = copies.get(node.all_input_nodes[-1])  # copy(self, src)
                if val is not None and val.dtype == node.meta["val"].dtype:
                    copies[node] = val
        for node, val in reversed(copies.items()):
            is_read = any(map(is_supported, node.users))
            if not is_read and (node in large or node.meta["val"].shape == val.shape):
                self.reject(node, "copy of a constant")

    def is_node_supported(
        self, submodules: Mapping[str, torch.nn.Module], node: torch.fx.Node
    ) -> bool:
        return self._is_node_supported(node)

    def _is_node_supported(self, node: torch.fx.Node) -> bool:
        if node not in self._node_support:
            self._node_support[node] = self._check_node_support(node)
        return self._node_support[node]

    def _check_node_support(self, node: torch.fx.Node) -> bool:  # noqa: C901
        if node in self.unsupported_fusable_nodes:
            self.log_skip(node, "fusable pattern has an unsupported tensor dtype")
            return False

        # Asserts and the symbolic comparisons feeding them are removed during
        # preprocessing, so their SymBool values never need to be represented.
        is_assert_chain = node.target in RemoveAssertsTransform.assert_ops or (
            len(node.users) > 0
            and all(
                user.target in RemoveAssertsTransform.assert_ops for user in node.users
            )
        )
        if not is_assert_chain and any(
            isinstance(arg.meta.get("val"), (torch.SymFloat, torch.SymBool))
            for arg in [node, *node.all_input_nodes]
        ):
            self.log_skip(node, "symbolic float or bool values are not supported")
            return False

        if utils.is_symint_node(node) and any(
            not self._is_node_supported(user) for user in node.users
        ):
            self.log_skip(node, "symbolic scalar has an unsupported consumer")
            return False

        # Check if tensor node dtype is supported by vulkan
        if utils.is_tensor_node(node) and not utils.io_dtypes_are_supported(node):
            self.log_skip(node, "dtype not supported")
            return False

        if self.unsupported_dtypes and any(
            isinstance(value, torch.Tensor) and value.dtype in self.unsupported_dtypes
            for arg in [node, *node.all_input_nodes]
            for value in tree_leaves(arg.meta.get("val"))
        ):
            self.log_skip(node, "tensor dtype not supported by this backend")
            return False

        if node.op == "call_function":
            # Apply nn module allowlist and blocklist
            if self.nn_module_allowlist is not None:
                if not utils.node_comes_from_any_nn_module_in_set(
                    node, self.nn_module_allowlist
                ):
                    self.log_skip(node, "source nn.Module is not in allowlist")
                    return False

            if self.nn_module_blocklist is not None:
                if utils.node_comes_from_any_nn_module_in_set(
                    node, self.nn_module_blocklist
                ):
                    self.log_skip(node, "source nn.Module is in blocklist")
                    return False

            # Check if this node is part of a fusable subgraph
            if node in self.fusable_nodes:
                return True

        if not self.downcast_64_bit:
            native_dtypes = utils.DtypeSetList(
                utils.ALL_T - {torch.int64, torch.float64}
            )
            dtype_valid, dtype_reason = utils.check_node_dtypes(
                node, native_dtypes, native_dtypes
            )
            if not dtype_valid:
                self.log_skip(node, f"{dtype_reason} with downcast_64_bit disabled")
                return False

        target = node.target
        if (
            node.target == torch.ops.higher_order.auto_functionalized
            or node.target == torch.ops.higher_order.auto_functionalized_v2
        ):
            first_arg = node.args[0]
            assert isinstance(first_arg, torch._ops.OpOverload)
            target = first_arg.name()

        is_linear_permute, target_linear_is_compatible = self.is_linear_permute(node)
        if is_linear_permute and target_linear_is_compatible:
            return True
        elif is_linear_permute:
            # Skip so that the permute can be fused into a linear by another backend
            self.log_skip(node, "permute node of non compatible linear node")
            return False

        features = self.op_features_overrides.get(target)
        if features is None:
            if target in vulkan_supported_ops:
                features = vulkan_supported_ops[target]
            # For some ops, i.e. custom ops the name is registered instead of the
            # OpOverload object.
            elif hasattr(target, "name") and target.name() in vulkan_supported_ops:
                features = vulkan_supported_ops[target.name()]
            else:
                self.log_skip(node, "no operator implementation")
                return False

        assert features is not None

        # Check per-operator dtype constraints (fail fast before other checks)
        dtype_valid, dtype_reason = features.check_dtypes(node)
        if not dtype_valid:
            self.log_skip(node, dtype_reason)
            return False

        if not features.are_node_inputs_supported_fn(node):
            self.log_skip(node, "op args not supported")
            return False

        if (
            features.are_node_inputs_supported_with_constants_fn is not None
            and not features.are_node_inputs_supported_with_constants_fn(
                node, self.constant_nodes
            )
        ):
            self.log_skip(node, "op args are not constant where required")
            return False

        if not features.supports_highdim and utils.op_contains_high_dim_tensor(node):
            self.log_skip(node, "op does not support high dim tensors")
            return False

        if self.require_dynamic_shapes and not features.supports_resize:
            self.log_skip(node, "no dynamic shape support")
            return False

        is_compatible, reason = self.node_is_compatible(node, features=features)
        if not is_compatible:
            self.log_skip(node, reason)

        return is_compatible


def parse_compile_options(compile_options: Dict[str, Any]) -> List[CompileSpec]:
    compile_specs = []

    for key, value in compile_options.items():
        if key == "external_constants_max_data_bytes":
            # Validate at the user-facing option boundary. Preprocess and the
            # data store repeat validation because they can be called directly.
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                or value >= 1 << 64
            ):
                raise ValueError(
                    "external_constants_max_data_bytes must be a positive uint64"
                )
            compile_specs.append(CompileSpec(key, value.to_bytes(8, "little")))
            continue

        if key == "skip_fusion_patterns":
            if (
                isinstance(value, str)
                or not set(value) <= vk_patterns.fusable_patterns.keys()
            ):
                raise ValueError(
                    "skip_fusion_patterns must be a collection of pattern names "
                    f"from {sorted(vk_patterns.fusable_patterns)}, got {value!r}"
                )
            compile_specs.append(CompileSpec(key, ",".join(sorted(value)).encode()))
            continue

        if isinstance(value, (VkStorageType, VkMemoryLayout)):
            value_bytes = int(value).to_bytes(4, byteorder="little")
            compile_specs.append(CompileSpec(key, value_bytes))

        if isinstance(value, bool):
            value_bytes = value.to_bytes(1, byteorder="little")
            compile_specs.append(CompileSpec(key, value_bytes))

        if key == "texture_limits":
            compile_specs.append(
                CompileSpec(
                    "texture_limits_x", int(value[0]).to_bytes(4, byteorder="little")
                )
            )
            compile_specs.append(
                CompileSpec(
                    "texture_limits_y", int(value[1]).to_bytes(4, byteorder="little")
                )
            )
            compile_specs.append(
                CompileSpec(
                    "texture_limits_z", int(value[2]).to_bytes(4, byteorder="little")
                )
            )

        # Unhandled options are ignored

    return compile_specs


def instance_norms_split_from_affine_repeats(
    partitions: Iterable[Partition],
) -> Set[torch.fx.Node]:
    """
    The batch norms without stats in ``partitions`` whose affine args are read
    through an identity ``repeat`` (as F.instance_norm does for a batch of 1)
    that is not in the same partition.

    Such a norm receives the repeat's output as a runtime input, which
    ReplaceInstanceNormPass cannot unwrap to a constant. Even a delegated repeat
    can land in another partition, for instance when it has other users on a path
    that leaves the norm's partition and re-enters it.
    """
    partition_of = {
        node: partition.id for partition in partitions for node in partition.nodes
    }
    split = set()
    for node, partition_id in partition_of.items():
        if node.target != exir_ops.edge.aten._native_batch_norm_legit.no_stats:
            continue
        for affine_arg in (node.args[1], node.args[2]):
            if (
                unwrap_identity_repeat(affine_arg) is not affine_arg
                and partition_of.get(affine_arg) != partition_id
            ):
                split.add(node)
    return split


@final
class VulkanPartitioner(Partitioner):
    def __init__(
        self,
        compile_options: Optional[Dict[str, Any]] = None,
        operator_blocklist: Optional[List[OpKey]] = None,
        operator_allowlist: Optional[List[OpKey]] = None,
        nn_module_blocklist: Optional[List[str]] = None,
        nn_module_allowlist: Optional[List[str]] = None,
        op_features_overrides: Optional[Dict[OpKey, OpFeatures]] = None,
        unsupported_dtypes: Optional[Set[torch.dtype]] = None,
    ) -> None:
        self.op_features_overrides = op_features_overrides
        self.unsupported_dtypes = unsupported_dtypes
        self.options: Dict[str, Any] = {}
        if compile_options is not None:
            self.options = compile_options

        compile_spec = parse_compile_options(self.options)
        self.delegation_spec = DelegationSpec(VulkanBackend.__name__, compile_spec)

        self.operator_blocklist: Set[OpKey] = set()
        if operator_blocklist is not None:
            for entry in operator_blocklist or []:
                self.operator_blocklist.add(entry)

        self.operator_allowlist: Optional[Set[OpKey]] = None
        if operator_allowlist is not None:
            self.operator_allowlist = set()
            for entry in operator_allowlist:
                assert self.operator_allowlist is not None
                self.operator_allowlist.add(entry)

        self.nn_module_blocklist: Optional[Set[str]] = None
        if nn_module_blocklist is not None:
            self.nn_module_blocklist = set()
            for entry in nn_module_blocklist or []:
                assert self.nn_module_blocklist is not None
                self.nn_module_blocklist.add(entry)

        self.nn_module_allowlist: Optional[Set[str]] = None
        if nn_module_allowlist is not None:
            self.nn_module_allowlist = set()
            for entry in nn_module_allowlist:
                assert self.nn_module_allowlist is not None
                self.nn_module_allowlist.add(entry)

    def ops_to_not_decompose(
        self, ep: ExportedProgram
    ) -> Tuple[List[torch._ops.OpOverload], Optional[Callable[[torch.fx.Node], bool]]]:
        # Keep an op whole only where this partitioner will take it. A node it
        # declines (operator or module filters, limits, dtypes) is decomposed
        # instead, so its pieces can run elsewhere; kept whole, it would reach
        # no backend and fail the export. The same goes for an op on
        # generated data, whose partition may be dropped (reads_tensor_data),
        # and for control-flow submodules, e.g. a torch.cond branch: only the
        # top-level graph is partitioned.
        preserved = {op: aten_to_edge(op) for op in ops_not_to_decompose}
        edge_ops = set(preserved.values())
        supported = self.make_supported_operators(
            constant_nodes=utils.get_constant_nodes(ep)
        )

        def filter_fn(node: torch.fx.Node) -> bool:
            # The node holds the ATen op before decomposition, and the edge op
            # when lowering checks what was left undelegated. The support checks
            # key on the edge op.
            target = node.target
            edge_op = target if target in edge_ops else preserved.get(target)
            if node.op != "call_function" or edge_op is None:
                return True
            if node.graph is not ep.graph_module.graph or not reads_tensor_data(node):
                return False
            node.target = edge_op
            try:
                return supported.is_node_supported({}, node)
            finally:
                node.target = target

        return (ops_not_to_decompose, filter_fn)

    def make_supported_operators(
        self,
        fusable_subgraphs: Optional[List[PatternMatch]] = None,
        constant_nodes: Optional[Set[torch.fx.Node]] = None,
        op_features_overrides: Optional[Dict[OpKey, OpFeatures]] = None,
        operator_allowlist: Optional[Set[OpKey]] = None,
        operator_blocklist: Optional[Set[OpKey]] = None,
    ) -> VulkanSupportedOperators:
        """The node support checker partition() uses, built from this
        partitioner's options. The optional arguments replace the
        corresponding partitioner settings."""
        # small_texture_limits opts into the conservative 3D texture limit that is
        # compatible with most desktop/laptop GPUs (the Vulkan spec only guarantees
        # 2048). An explicit texture_limits always takes precedence.
        if "texture_limits" in self.options:
            texture_limits: utils.ImageExtents = self.options["texture_limits"]
        elif self.options.get("small_texture_limits", False):
            texture_limits = utils.SMALL_TEXTURE_LIMITS
        else:
            texture_limits = utils.DEFAULT_TEXTURE_LIMITS
        buffer_limit: int = self.options.get("buffer_limit", utils.DEFAULT_BUFFER_LIMIT)
        return VulkanSupportedOperators(
            texture_limits,
            buffer_limit,
            require_dynamic_shape=self.options.get("require_dynamic_shapes", False),
            skip_bool_tensors=self.options.get("skip_bool_tensors", False),
            operator_blocklist=(
                self.operator_blocklist
                if operator_blocklist is None
                else operator_blocklist
            ),
            operator_allowlist=(
                self.operator_allowlist
                if operator_allowlist is None
                else operator_allowlist
            ),
            fusable_subgraphs=fusable_subgraphs,
            nn_module_blocklist=self.nn_module_blocklist,
            nn_module_allowlist=self.nn_module_allowlist,
            downcast_64_bit=self.options.get("downcast_64_bit", True),
            op_features_overrides=(
                self.op_features_overrides
                if op_features_overrides is None
                else op_features_overrides
            ),
            constant_nodes=constant_nodes,
            unsupported_dtypes=self.unsupported_dtypes,
        )

    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        # Run the CapabilityBasedPartitioner to return the largest possible
        # subgraphs containing the nodes with the tags
        partition_tags = {}

        # Get all fusable subgraphs from fuse_patterns
        fusable_subgraphs = vk_patterns.get_all_fusable_subgraphs(
            exported_program.graph_module,
            self.options.get("skip_fusion_patterns", ()),
        )

        operator_support = self.make_supported_operators(
            fusable_subgraphs=fusable_subgraphs,
            constant_nodes=utils.get_constant_nodes(exported_program),
        )
        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            operator_support,
            allows_single_node_partition=True,
        )
        # Support is checked node by node, but an instance norm is only delegable
        # if the repeats of its affine args share its partition. Keep the norms
        # that ended up apart on the CPU and partition again until none do.
        while True:
            # A backend with its own op features, such as WebGPU, has other limits
            if not self.op_features_overrides:
                operator_support.reject_runtime_limits(exported_program.graph)
            partition_list = capability_partitioner.propose_partitions()
            split_norms = instance_norms_split_from_affine_repeats(partition_list)
            if not split_norms:
                break
            for node in split_norms:
                operator_support.reject(
                    node, "affine arg repeat is not in the same partition"
                )
        for partition in partition_list:
            nodes = {*partition.nodes}
            inputs = {arg for n in nodes for arg in n.all_input_nodes} - nodes
            outputs = {user for n in nodes for user in n.users} - nodes
            vals = [n.meta["val"] for n in inputs if utils.is_single_tensor_node(n)]
            is_scalar = [maybe_get_fake_constant(v) is not None for v in vals]
            # The export stops if one returns nothing or reads only scalars (see #22310)
            if not outputs or (is_scalar and all(is_scalar)):
                for node in partition.nodes:
                    operator_support.log_skip(node, "no outputs or only scalar inputs")
                continue
            for node in partition.nodes:
                tag = f"tag{partition.id}"
                node.meta["delegation_tag"] = tag
                partition_tags[tag] = self.delegation_spec

        pl = len(partition_tags)
        if pl == 0:
            logger.warning("No Vulkan subgraphs can be partitioned!")
        else:
            logger.info(f"Found {pl} Vulkan subgraphs to be partitioned.")

        tag_constant_data(exported_program)
        tag_mutated_buffer(exported_program)

        return PartitionResult(
            tagged_exported_program=exported_program, partition_tags=partition_tags
        )
