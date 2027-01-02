# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from typing import Any, Callable, Dict, final, List, Optional, Tuple

import executorch.backends.vulkan.utils as vk_utils

import torch
from executorch.backends.vulkan.op_registry import (
    allow_node,
    get_op_features,
    OpFeatures,
    OpKey,
    vulkan_supported_ops,
)
from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
    VulkanPartitioner,
    VulkanSupportedOperators,
)
from executorch.exir.backend.partitioner import Partitioner, PartitionResult
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import ExportedProgram
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._pytree import tree_leaves


def _arange_start_step_are_static(node: torch.fx.Node) -> bool:
    # The kernel resizes for a SymInt end (e.g. arange(x.shape[1])); a SymInt
    # start or step stays on CPU.
    return not any(
        isinstance(arg, torch.fx.Node) for arg in (node.args[:1] + node.args[2:3])
    )


def _scalar_tensor_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    # A SymInt value (e.g. scalar_tensor(x.shape[1])) is read live by the kernel.
    value = node.args[0]
    if isinstance(value, torch.fx.Node):
        return isinstance(value.meta.get("val"), torch.SymInt)
    return vulkan_check(node)


def _has_static_shape(x: torch.fx.Node) -> bool:
    return all(isinstance(d, int) for d in x.meta["val"].shape)


def _all_shapes_static(node: torch.fx.Node) -> bool:
    values = [node.meta.get("val")] + [n.meta.get("val") for n in node.all_input_nodes]
    return all(
        all(isinstance(d, int) for d in value.shape)
        for value in tree_leaves(values)
        if isinstance(value, torch.Tensor)
    )


def _static_shape_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    return _all_shapes_static(node) and vulkan_check(node)


def _no_resize_features(target: OpKey) -> OpFeatures:
    """The Vulkan features of `target` for a WebGPU kernel without a resize
    hook: a dynamic-shaped node stays on CPU, and require_dynamic_shapes keeps
    every node of it there."""
    features = _webgpu_features(target, _static_shape_check)
    features.supports_resize = False
    return features


def _webgpu_features(
    target: OpKey,
    check: Callable[[torch.fx.Node, Callable[[torch.fx.Node], bool]], bool],
    dtypes: Optional[vk_utils.DtypeSet] = None,
) -> OpFeatures:
    """A copy of the Vulkan features of `target` whose input check is
    `check(node, vulkan_check)`, optionally with narrower dtypes."""
    vulkan_features = vulkan_supported_ops[target]
    vulkan_check = vulkan_features.are_node_inputs_supported_fn or allow_node
    features = copy.copy(vulkan_features)
    features.are_node_inputs_supported_fn = lambda node: check(node, vulkan_check)
    if dtypes is not None:
        features.inputs_dtypes = vk_utils.DtypeSetList(dtypes)
        features.outputs_dtypes = vk_utils.DtypeSetList(dtypes)
    return features


def _layer_norm_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    # The kernel normalizes over the last dim only; leading normalized dims
    # are allowed only when they are 1.
    normalized_shape = node.args[1]
    if not isinstance(normalized_shape, (list, tuple)):
        return False
    return all(d == 1 for d in normalized_shape[:-1]) and vulkan_check(node)


# int64 tensors run as int32 on device.
_DEVICE_DTYPE = {torch.int64: torch.int32}

# Conversions the WebGPU copy kernels implement besides a copy within one dtype.
_WEBGPU_CONVERSIONS = {
    (torch.int32, torch.float32),
    (torch.bool, torch.float32),
    (torch.float32, torch.int32),
}


def _copy_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    # A copy within one dtype, or a conversion between int32 or bool and fp32.
    # The Vulkan registry advertises more conversions than the WebGPU kernels have.
    src = node.args[0]
    if not isinstance(src, torch.fx.Node):
        return False
    src_dtype = src.meta["val"].dtype
    dst_dtype = node.meta["val"].dtype
    src_dtype = _DEVICE_DTYPE.get(src_dtype, src_dtype)
    dst_dtype = _DEVICE_DTYPE.get(dst_dtype, dst_dtype)
    supported = src_dtype == dst_dtype or (src_dtype, dst_dtype) in _WEBGPU_CONVERSIONS
    return supported and vulkan_check(node)


def _permute_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    # The WebGPU kernel moves 4-byte elements only.
    src = node.args[0]
    return (
        isinstance(src, torch.fx.Node)
        and src.meta["val"].dtype in (torch.float32, torch.int32, torch.int64)
        and vulkan_check(node)
    )


def _binary_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    # The WebGPU kernels compute in fp32 only; Vulkan's also take int32.
    # InsertDtypePromotionPass later casts an integer operand to fp32 when the
    # other one is fp32. It also casts int32 with int64, which would round
    # integers above 2^24, so that stays on CPU like other integer operands.
    dtypes = {
        arg.meta["val"].dtype for arg in node.args[:2] if isinstance(arg, torch.fx.Node)
    }
    return (
        torch.float32 in dtypes
        and node.meta["val"].dtype in (torch.float32, torch.bool)
        and vulkan_check(node)
    )


def _compare_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    # The kernel compares element by element and does not broadcast. Shapes that
    # differ only in leading 1s are fine, except that a resize gives the output
    # the first operand's shape.
    lhs, rhs, out = (n.meta["val"] for n in (*node.args[:2], node))
    if not all(
        statically_known_true(operand.numel() == out.numel()) for operand in (lhs, rhs)
    ):
        return False
    if lhs.dim() != out.dim() and not _all_shapes_static(node):
        return False
    return _binary_check(node, vulkan_check)


def _constant_pad_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    if not _static_shape_check(node, vulkan_check):
        return False
    # A negative amount crops, which the kernel does not do.
    if any(pad < 0 for pad in node.args[1]):
        return False
    # It copies 4-byte elements and writes the pad value as fp32, whose bits
    # match an integer's only for 0.
    dtype = node.meta["val"].dtype
    value = node.args[2] if len(node.args) > 2 else node.kwargs.get("value", 0)
    return dtype == torch.float32 or (
        dtype in (torch.int32, torch.int64) and value in (0, None)
    )


def _constant_pad_features() -> OpFeatures:
    features = _webgpu_features(
        exir_ops.edge.aten.constant_pad_nd.default, _constant_pad_check
    )
    features.supports_resize = False
    return features


# FuseClampPass folds a convolution whose only user is one of these into
# et_vk.conv_with_clamp, which has no transposed path.
_CLAMP_ACTIVATIONS = (
    exir_ops.edge.aten.relu.default,
    exir_ops.edge.aten.hardtanh.default,
)


def _convolution_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    if not node.args[6]:
        return vulkan_check(node)
    x = node.args[0]
    # Transposed: the kernels have no resize hook, so the input must be static.
    if not isinstance(x, torch.fx.Node) or not _has_static_shape(x):
        return False
    if len(node.users) == 1 and next(iter(node.users)).target in _CLAMP_ACTIVATIONS:
        return False
    # A 3-D one runs on the transposed 2-D kernels with H = 1; the Vulkan check
    # rejects every transposed 1-D convolution.
    if len(x.meta["val"].shape) == 3:
        return True
    return vulkan_check(node)


def _sum_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    # A bool input is counted (int64, downcast to int32, or fp32 output); a
    # float input keeps its dtype.
    x = node.args[0]
    assert isinstance(x, torch.fx.Node)
    in_dtype = x.meta["val"].dtype
    out_dtype = node.meta["val"].dtype
    if in_dtype == torch.bool:
        allowed = out_dtype in (torch.int32, torch.int64, torch.float32)
    else:
        allowed = out_dtype == in_dtype
    return allowed and vulkan_check(node)


def _sum_features() -> OpFeatures:
    features = _webgpu_features(exir_ops.edge.aten.sum.dim_IntList, _sum_check)
    features.inputs_dtypes = vk_utils.DtypeSetList(vk_utils.FP_T | vk_utils.BOOL_T)
    features.outputs_dtypes = vk_utils.DtypeSetList(vk_utils.FP_T | vk_utils.INT_T)
    return features


def _fp32_unary_features() -> OpFeatures:
    return OpFeatures(
        inputs_storage=vk_utils.ANY_STORAGE,
        inputs_dtypes={torch.float32},
        supports_resize=True,
    )


# The WebGPU runtime takes only fp32 host tensors for float data, and none of
# its kernels converts fp16 to or from fp32, so no node with an fp16 tensor can
# run in a WebGPU partition.
_UNSUPPORTED_DTYPES = {torch.float16}

# Ops whose WebGPU kernels cover less (or more) than the Vulkan registry
# advertises, so unsupported forms stay on CPU instead of failing at delegate
# init, and WebGPU-only kernels are delegated.
_WEBGPU_OP_FEATURES: Dict[OpKey, OpFeatures] = {
    # The clamp kernel reads and writes array<f32>; the Vulkan registry also
    # advertises int32 for it.
    exir_ops.edge.aten.clamp.default: _webgpu_features(
        exir_ops.edge.aten.clamp.default,
        lambda node, vulkan_check: vulkan_check(node),
        dtypes={torch.float32},
    ),
    # fp32 and int32 kernels only; int64 is downcast to int32 on device.
    exir_ops.edge.aten.arange.start_step: OpFeatures(
        inputs_storage=vk_utils.ANY_STORAGE,
        inputs_dtypes={torch.float32, torch.int32, torch.int64},
        are_node_inputs_supported_fn=_arange_start_step_are_static,
        supports_resize=True,
    ),
    # EXIR keeps scalar_tensor in the ATen dialect; register both keys.
    exir_ops.edge.aten.scalar_tensor.default: _webgpu_features(
        exir_ops.edge.aten.scalar_tensor.default, _scalar_tensor_check
    ),
    torch.ops.aten.scalar_tensor.default: _webgpu_features(
        torch.ops.aten.scalar_tensor.default, _scalar_tensor_check
    ),
    exir_ops.edge.aten.native_layer_norm.default: _webgpu_features(
        exir_ops.edge.aten.native_layer_norm.default, _layer_norm_check
    ),
    exir_ops.edge.aten._to_copy.default: _webgpu_features(
        exir_ops.edge.aten._to_copy.default, _copy_check
    ),
    exir_ops.edge.dim_order_ops._to_dim_order_copy.default: _webgpu_features(
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default, _copy_check
    ),
    exir_ops.edge.aten.permute.default: _webgpu_features(
        exir_ops.edge.aten.permute.default, _permute_check
    ),
    exir_ops.edge.aten.permute_copy.default: _webgpu_features(
        exir_ops.edge.aten.permute_copy.default, _permute_check
    ),
    exir_ops.edge.aten.convolution.default: _webgpu_features(
        exir_ops.edge.aten.convolution.default,
        _convolution_check,
        dtypes={torch.float32},
    ),
    exir_ops.edge.aten.sum.dim_IntList: _sum_features(),
    exir_ops.edge.aten.mul.Scalar: _webgpu_features(
        exir_ops.edge.aten.mul.Scalar,
        lambda node, vulkan_check: vulkan_check(node),
        dtypes={torch.float32},
    ),
    **{
        target: _webgpu_features(target, _binary_check)
        for target in (
            exir_ops.edge.aten.add.Tensor,
            exir_ops.edge.aten.sub.Tensor,
            exir_ops.edge.aten.mul.Tensor,
            exir_ops.edge.aten.div.Tensor,
            exir_ops.edge.aten.div.Tensor_mode,
            exir_ops.edge.aten.minimum.default,
            exir_ops.edge.aten.pow.Tensor_Tensor,
        )
    },
    **{
        target: _webgpu_features(target, _compare_check)
        for target in (
            exir_ops.edge.aten.eq.Tensor,
            exir_ops.edge.aten.lt.Tensor,
            exir_ops.edge.aten.le.Tensor,
            exir_ops.edge.aten.gt.Tensor,
            exir_ops.edge.aten.ge.Tensor,
        )
    },
    exir_ops.edge.aten.constant_pad_nd.default: _constant_pad_features(),
    # The Vulkan registry marks these resizable; their WebGPU kernels have no
    # resize hook yet.
    **{
        target: _no_resize_features(target)
        for target in (
            exir_ops.edge.aten._native_batch_norm_legit_no_training.default,
            exir_ops.edge.aten.gather.default,
            exir_ops.edge.aten.index.Tensor,
            exir_ops.edge.aten.index_select.default,
            exir_ops.edge.aten.leaky_relu.default,
            exir_ops.edge.aten.max_pool2d_with_indices.default,
        )
    },
    exir_ops.edge.aten.elu.default: _fp32_unary_features(),
    exir_ops.edge.aten.erf.default: _fp32_unary_features(),
    exir_ops.edge.aten.silu.default: _fp32_unary_features(),
}


# The edge forms of the ops that ops_to_not_decompose keeps whole: Vulkan's
# kept ops, and silu.
_KEPT_EDGE_OPS: Dict[torch._ops.OpOverload, OpKey] = {
    torch.ops.aten.hardswish.default: exir_ops.edge.aten.hardswish.default,
    torch.ops.aten.pixel_shuffle.default: exir_ops.edge.aten.pixel_shuffle.default,
    torch.ops.aten.silu.default: exir_ops.edge.aten.silu.default,
    torch.ops.aten.upsample_nearest2d.vec: exir_ops.edge.aten.upsample_nearest2d.vec,
}


# Vulkan fusion patterns whose fused ops the WebGPU runtime does not implement.
_WEBGPU_SKIP_FUSION_PATTERNS = {"conv2d_with_epilogue"}

_MUL_TARGETS = (torch.ops.aten.mul.Tensor, exir_ops.edge.aten.mul.Tensor)


@final
class WebGPUPartitioner(Partitioner):
    """WebGPU frontend for the Vulkan partitioning and serialization path."""

    def __init__(
        self,
        compile_options: Optional[Dict[str, Any]] = None,
        operator_blocklist: Optional[List[OpKey]] = None,
        operator_allowlist: Optional[List[OpKey]] = None,
        nn_module_blocklist: Optional[List[str]] = None,
        nn_module_allowlist: Optional[List[str]] = None,
    ) -> None:
        compile_options = dict(compile_options or {})
        compile_options["skip_fusion_patterns"] = {
            *compile_options.get("skip_fusion_patterns", ()),
            *_WEBGPU_SKIP_FUSION_PATTERNS,
        }
        self._vulkan_partitioner = VulkanPartitioner(
            compile_options=compile_options,
            operator_blocklist=operator_blocklist,
            operator_allowlist=operator_allowlist,
            nn_module_blocklist=nn_module_blocklist,
            nn_module_allowlist=nn_module_allowlist,
            op_features_overrides=_WEBGPU_OP_FEATURES,
            unsupported_dtypes=_UNSUPPORTED_DTYPES,
        )

    def ops_to_not_decompose(
        self, ep: ExportedProgram
    ) -> Tuple[List[torch._ops.OpOverload], Optional[Callable[[torch.fx.Node], bool]]]:
        ops, vulkan_filter = self._vulkan_partitioner.ops_to_not_decompose(ep)
        ops = ops + [torch.ops.aten.silu.default]
        # A kept op that is not delegated fails lowering, so each is kept only
        # where WebGPU will delegate it, e.g. not in fp16.
        kept = {op: _KEPT_EDGE_OPS[op] for op in ops if op in _KEPT_EDGE_OPS}
        support = self._kept_op_support(kept)
        # filter_fn sees the aten form, and the edge form when lowering checks
        # what was left undelegated.
        kept_targets = set(kept) | set(kept.values())

        def filter_fn(node: torch.fx.Node) -> bool:
            if node.target in (
                torch.ops.aten.silu.default,
                exir_ops.edge.aten.silu.default,
            ):
                return self._keeps_silu(node, ep, support)
            vulkan_keeps = vulkan_filter is None or vulkan_filter(node)
            if node.target in kept_targets:
                return vulkan_keeps and self._is_delegated_where_kept(node, ep, support)
            return vulkan_keeps

        return ops, filter_fn

    def _kept_op_support(
        self, kept: Dict[torch._ops.OpOverload, OpKey]
    ) -> VulkanSupportedOperators:
        """The partitioner's own node support check, also accepting the aten
        forms of the kept ops in `kept` that ops_to_not_decompose sees before
        the edge conversion."""
        vulkan = self._vulkan_partitioner
        allowlist = vulkan.operator_allowlist
        if allowlist is not None:
            allowlist = allowlist | {
                op for op, edge_op in kept.items() if edge_op in allowlist
            }
        blocklist = vulkan.operator_blocklist | {
            op for op, edge_op in kept.items() if edge_op in vulkan.operator_blocklist
        }
        return vulkan.make_supported_operators(
            op_features_overrides={
                **_WEBGPU_OP_FEATURES,
                **{
                    op: _WEBGPU_OP_FEATURES.get(edge_op) or get_op_features(edge_op)
                    for op, edge_op in kept.items()
                },
            },
            operator_allowlist=allowlist,
            operator_blocklist=blocklist,
        )

    def _is_delegated_where_kept(
        self,
        node: torch.fx.Node,
        ep: ExportedProgram,
        support: VulkanSupportedOperators,
    ) -> bool:
        """Whether the partitioner will delegate `node` if it is kept whole. A
        kept op that is not delegated fails lowering, so keep it only in the
        top-level graph (control-flow submodules are not partitioned) and where
        it passes the partitioner's support check, e.g. fp32 for a kernel that
        reads fp32. Elsewhere it decomposes as usual."""
        return node.graph is ep.graph_module.graph and support.is_node_supported(
            {}, node
        )

    def _keeps_silu(
        self,
        node: torch.fx.Node,
        ep: ExportedProgram,
        support: VulkanSupportedOperators,
    ) -> bool:
        """Whether `node` stays an aten.silu for the WebGPU silu kernel: only
        where it will be delegated (_is_delegated_where_kept). Where it feeds a
        mul it decomposes to x * sigmoid(x), as before, so the SwiGLU fusion
        still matches.
        """
        return not any(
            user.target in _MUL_TARGETS for user in node.users
        ) and self._is_delegated_where_kept(node, ep, support)

    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        return self._vulkan_partitioner.partition(exported_program)
