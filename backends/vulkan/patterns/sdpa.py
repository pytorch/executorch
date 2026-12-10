# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Optional

import executorch.backends.vulkan.utils as utils

import torch

from executorch.backends.vulkan.patterns.pattern_registry import (
    PatternMatch,
    register_pattern_detector,
    register_pattern_replacement,
)

from executorch.exir import ExportedProgram
from torch.fx.operator_schemas import normalize_function


def is_update_cache_node(node: Any) -> bool:
    return utils.node_has_target(node, "llama::update_cache")


def is_custom_sdpa_node(node: Any) -> bool:
    return utils.node_has_target(node, "llama::custom_sdpa")


def find_cache_update(
    cache_node: torch.fx.Node,
    start_pos_node: torch.fx.Node,
    nodes_before_attention: set[torch.fx.Node],
) -> Optional[torch.fx.Node]:
    for user in cache_node.users:
        if not (
            is_update_cache_node(user)
            and not user.users
            and user in nodes_before_attention
        ):
            continue
        normalized = normalize_function(
            user.target, user.args, user.kwargs, normalize_to_only_use_kwargs=True
        )
        if (
            normalized is not None
            and normalized.kwargs["cache"] is cache_node
            and normalized.kwargs["start_pos"] is start_pos_node
        ):
            return user

    return None


class KVCacheSDPAMatch(PatternMatch):
    def __init__(self, custom_sdpa_node: torch.fx.Node) -> None:
        self.anchor_node = custom_sdpa_node
        self.match_found = False
        self.all_nodes = [self.anchor_node]

        normalized = normalize_function(
            custom_sdpa_node.target,
            custom_sdpa_node.args,
            custom_sdpa_node.kwargs,
            normalize_to_only_use_kwargs=True,
        )
        if normalized is None:
            return
        arguments = normalized.kwargs
        if not utils.llm_sdpa_arguments_supported(arguments):
            return
        self.query_node = arguments["query"]
        self.key_cache_node = arguments["key"]
        self.value_cache_node = arguments["value"]
        self.start_pos_node = arguments["start_pos"]
        self.attn_mask_node = arguments["attn_mask"]
        self.dropout_p_node = arguments["drpout_p"]
        self.is_causal_node = arguments["is_causal"]
        self.scale_node = arguments["scale"]

        nodes_before_attention = set()
        for node in custom_sdpa_node.graph.nodes:
            if node is self.anchor_node:
                break
            nodes_before_attention.add(node)

        self.update_key_cache_node = find_cache_update(
            self.key_cache_node, self.start_pos_node, nodes_before_attention
        )

        self.key_projection_node = None
        if self.update_key_cache_node is not None:
            self.key_projection_node = normalize_function(
                self.update_key_cache_node.target,
                self.update_key_cache_node.args,
                self.update_key_cache_node.kwargs,
                normalize_to_only_use_kwargs=True,
            ).kwargs["value"]

        self.update_value_cache_node = find_cache_update(
            self.value_cache_node, self.start_pos_node, nodes_before_attention
        )

        self.value_projection_node = None
        if self.update_value_cache_node is not None:
            self.value_projection_node = normalize_function(
                self.update_value_cache_node.target,
                self.update_value_cache_node.args,
                self.update_value_cache_node.kwargs,
                normalize_to_only_use_kwargs=True,
            ).kwargs["value"]

        key_cache_users = {self.anchor_node, self.update_key_cache_node}
        value_cache_users = {self.anchor_node, self.update_value_cache_node}
        self.match_found = (
            self.update_key_cache_node is not None
            and self.key_projection_node is not None
            and self.update_value_cache_node is not None
            and self.value_projection_node is not None
            and self.key_cache_node is not self.value_cache_node
            and self.update_key_cache_node is not self.update_value_cache_node
            and self.key_projection_node is not self.key_cache_node
            and self.key_projection_node is not self.value_cache_node
            and self.value_projection_node is not self.key_cache_node
            and self.value_projection_node is not self.value_cache_node
            and set(self.key_cache_node.users) == key_cache_users
            and set(self.value_cache_node.users) == value_cache_users
        )


@register_pattern_detector("causal_sdpa")
def find_causal_sdpa_patterns(
    node: torch.fx.Node,
) -> Optional[KVCacheSDPAMatch]:
    if not is_custom_sdpa_node(node):
        return None

    matched_pattern = KVCacheSDPAMatch(node)
    if matched_pattern.match_found:
        return matched_pattern

    return None


##
## Pattern Replacement
##


@register_pattern_replacement("causal_sdpa")
def replace_custom_sdpa_with_causal_sdpa(
    ep: Optional[ExportedProgram],
    graph_module: torch.fx.GraphModule,
    match: KVCacheSDPAMatch,
):
    assert match.update_key_cache_node is not None
    assert match.key_projection_node is not None
    assert match.update_value_cache_node is not None
    assert match.value_projection_node is not None

    with graph_module.graph.inserting_before(match.anchor_node):
        new_node = graph_module.graph.create_node(
            "call_function",
            torch.ops.llama.sdpa_with_kv_cache.default,
            args=(
                match.query_node,
                match.key_projection_node,
                match.value_projection_node,
                match.key_cache_node,
                match.value_cache_node,
                match.start_pos_node,
                1,
                match.attn_mask_node,
                match.dropout_p_node,
                match.is_causal_node,
                match.scale_node,
            ),
        )

    new_node.meta["val"] = match.anchor_node.meta["val"]
    match.anchor_node.replace_all_uses_with(new_node)

    # Manually erase update_cache nodes since DCE will not remove them since they
    # modify inputs (specifically, the cache args are modified)
    graph_module.graph.erase_node(match.update_key_cache_node)
    graph_module.graph.erase_node(match.update_value_cache_node)
