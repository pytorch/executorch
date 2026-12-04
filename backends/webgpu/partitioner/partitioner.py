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
    OpFeatures,
    OpKey,
    vulkan_supported_ops,
)
from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
    VulkanPartitioner,
    VulkanSupportedOperators,
)
from executorch.backends.vulkan.patterns.sdpa import llm_sdpa_has_attn_mask
from executorch.exir.backend.partitioner import Partitioner, PartitionResult
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import ExportedProgram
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


def _llm_sdpa_check(
    node: torch.fx.Node, vulkan_check: Callable[[torch.fx.Node], bool]
) -> bool:
    # The WebGPU SDPA has no attn_mask. Masked attention, and the cache updates
    # it reads, stay on CPU.
    return not llm_sdpa_has_attn_mask(node) and vulkan_check(node)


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


# Ops whose WebGPU kernels cover less (or more) than the Vulkan registry
# advertises, so unsupported forms stay on CPU instead of failing at delegate
# init, and WebGPU-only kernels are delegated.
_WEBGPU_OP_FEATURES: Dict[OpKey, OpFeatures] = {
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
        target: _webgpu_features(target, _llm_sdpa_check)
        for target in (
            "llama::sdpa_with_kv_cache",
            "llama::custom_sdpa",
            "llama::update_cache",
        )
    },
    # The Vulkan registry marks these resizable; their WebGPU kernels have no
    # resize hook yet.
    **{
        target: _no_resize_features(target)
        for target in (
            exir_ops.edge.aten._native_batch_norm_legit_no_training.default,
            exir_ops.edge.aten.constant_pad_nd.default,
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


# Vulkan fusion patterns whose fused ops the WebGPU runtime does not implement.
_WEBGPU_SKIP_FUSION_PATTERNS = {"conv2d_with_epilogue", "masked_sdpa"}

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
        )

    def ops_to_not_decompose(
        self, ep: ExportedProgram
    ) -> Tuple[List[torch._ops.OpOverload], Optional[Callable[[torch.fx.Node], bool]]]:
        ops, vulkan_filter = self._vulkan_partitioner.ops_to_not_decompose(ep)
        silu_support = self._silu_support()

        def filter_fn(node: torch.fx.Node) -> bool:
            if node.target in (
                torch.ops.aten.silu.default,
                exir_ops.edge.aten.silu.default,
            ):
                return self._keeps_silu(node, ep, silu_support)
            return vulkan_filter is None or vulkan_filter(node)

        return ops + [torch.ops.aten.silu.default], filter_fn

    def _silu_support(self) -> VulkanSupportedOperators:
        """The partitioner's own node support check, also accepting the aten
        silu that ops_to_not_decompose sees before the edge conversion."""
        vulkan = self._vulkan_partitioner
        aten_silu = torch.ops.aten.silu.default
        edge_silu = exir_ops.edge.aten.silu.default
        allowlist = vulkan.operator_allowlist
        if allowlist is not None and edge_silu in allowlist:
            allowlist = allowlist | {aten_silu}
        blocklist = vulkan.operator_blocklist
        if edge_silu in blocklist:
            blocklist = blocklist | {aten_silu}
        return vulkan.make_supported_operators(
            op_features_overrides={
                **_WEBGPU_OP_FEATURES,
                aten_silu: _WEBGPU_OP_FEATURES[edge_silu],
            },
            operator_allowlist=allowlist,
            operator_blocklist=blocklist,
        )

    def _keeps_silu(
        self,
        node: torch.fx.Node,
        ep: ExportedProgram,
        silu_support: VulkanSupportedOperators,
    ) -> bool:
        """Whether `node` stays an aten.silu for the WebGPU silu kernel.

        A kept op that is not delegated fails lowering, so keep it only where
        the partitioner will delegate it: in the top-level graph (control-flow
        submodules are not partitioned) and passing the partitioner's support
        check. Where it feeds a mul it decomposes to x * sigmoid(x), as before,
        so the SwiGLU fusion still matches.
        """
        return (
            node.graph is ep.graph_module.graph
            and not any(user.target in _MUL_TARGETS for user in node.users)
            and silu_support.is_node_supported({}, node)
        )

    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        return self._vulkan_partitioner.partition(exported_program)
