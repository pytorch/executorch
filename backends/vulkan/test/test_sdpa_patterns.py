# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from itertools import product
from operator import getitem

import torch

from executorch.backends.vulkan.op_registry import get_op_features
from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
    VulkanPartitioner,
    VulkanSupportedOperators,
)
from executorch.backends.vulkan.patterns.sdpa import (
    is_update_cache_node,
    KVCacheSDPAMatch,
    replace_custom_sdpa_with_causal_sdpa,
)
from executorch.backends.vulkan.utils import DEFAULT_TEXTURE_LIMITS
from executorch.backends.vulkan.vulkan_preprocess import VulkanBackend
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.operator_schemas import normalize_function


class SDPAWithKVCacheModel(torch.nn.Module):
    def __init__(self, form: str) -> None:
        super().__init__()
        self.form = form

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.form == "omitted":
            return torch.ops.llama.sdpa_with_kv_cache.default(
                query, key, value, key_cache, value_cache, 0, 3
            )
        return torch.ops.llama.sdpa_with_kv_cache.default(
            query,
            key,
            value,
            key_cache,
            value_cache,
            0,
            3,
            attn_mask=attn_mask if self.form == "masked_false" else None,
            is_causal=self.form == "true_no_mask",
        )


class KVCacheSDPAPatternTest(unittest.TestCase):
    def test_partition_exported_sdpa_with_kv_cache(self) -> None:
        for use_v2, form, dtype in product(
            (False, True),
            ("omitted", "false_no_mask", "true_no_mask", "masked_false"),
            # The ops take a float32 mask whatever the query dtype.
            (torch.float32, torch.float16),
        ):
            inputs = (
                torch.zeros(1, 3, 2, 8, dtype=dtype),
                torch.zeros(1, 3, 1, 8, dtype=dtype),
                torch.ones(1, 3, 1, 8, dtype=dtype),
                torch.zeros(1, 16, 1, 8, dtype=dtype),
                torch.ones(1, 16, 1, 8, dtype=dtype),
                torch.zeros(3, 16),
            )
            with self.subTest(use_v2=use_v2, form=form, dtype=dtype):
                with torch._export.config.patch(
                    enable_auto_functionalized_v2_for_export=use_v2
                ):
                    edge = to_edge(
                        torch.export.export(SDPAWithKVCacheModel(form), inputs),
                        compile_config=EdgeCompileConfig(_check_ir_validity=False),
                    )
                hop = (
                    torch.ops.higher_order.auto_functionalized_v2
                    if use_v2
                    else torch.ops.higher_order.auto_functionalized
                )
                self.assertEqual(
                    [
                        node.args[0]
                        for node in edge.exported_program().graph.nodes
                        if node.target == hop
                    ],
                    [torch.ops.llama.sdpa_with_kv_cache.default],
                )
                lowered = edge.to_backend(VulkanPartitioner())
                targets = [
                    node.target
                    for node in lowered.exported_program().graph.nodes
                    if node.op == "call_function" and node.target != getitem
                ]
                self.assertEqual(
                    targets,
                    (
                        [torch.ops.higher_order.executorch_call_delegate]
                        if form in ("true_no_mask", "masked_false")
                        else [hop]
                    ),
                )

    def test_preprocess_rejects_exported_noncausal_without_mask(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self, with_cache: bool, explicit_false: bool) -> None:
                super().__init__()
                self.with_cache = with_cache
                self.explicit_false = explicit_false

            def forward(self, query, key, value, key_cache, value_cache):
                kwargs = {"is_causal": False} if self.explicit_false else {}
                if self.with_cache:
                    return torch.ops.llama.sdpa_with_kv_cache.default(
                        query, key, value, key_cache, value_cache, 0, 3, **kwargs
                    )
                return torch.ops.llama.custom_sdpa.default(
                    query, key_cache, value_cache, 0, **kwargs
                )

        inputs = (
            torch.zeros(1, 3, 2, 8),
            torch.zeros(1, 3, 1, 8),
            torch.ones(1, 3, 1, 8),
            torch.zeros(1, 16, 1, 8),
            torch.ones(1, 16, 1, 8),
        )
        for with_cache, explicit_false in product((False, True), (False, True)):
            with self.subTest(with_cache=with_cache, explicit_false=explicit_false):
                program = torch.export.export(Model(with_cache, explicit_false), inputs)
                edge = to_edge(
                    program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
                )
                with self.assertRaisesRegex(ValueError, "Vulkan LLM SDPA requires"):
                    VulkanBackend.preprocess(edge.exported_program(), [])

    def test_partition_checks_normalized_llm_sdpa_arguments(self) -> None:
        for operator, edge, keywords, form in product(
            ("custom_sdpa", "sdpa_with_kv_cache"),
            (False, True),
            (False, True),
            (
                "omitted",
                "false_no_mask",
                "true_no_mask",
                "masked_false",
                "masked_true",
                "masked_wrong_rank",
                "masked_float_mask_half_query",
                "masked_half_mask_float_query",
                "masked_noncontiguous",
            ),
        ):
            with self.subTest(
                operator=operator, edge=edge, keywords=keywords, form=form
            ):
                target = (
                    getattr(exir_ops.edge.llama, operator).default
                    if edge
                    else getattr(torch.ops.llama, operator).default
                )
                graph = torch.fx.Graph()
                q, k, v, kc, vc, pos, mask = (
                    graph.placeholder(name)
                    for name in ("q", "k", "v", "kc", "vc", "pos", "mask")
                )
                fake_mode = FakeTensorMode()
                for tensor, sizes in (
                    (q, (1, 4, 2, 8)),
                    (k, (1, 4, 1, 8)),
                    (v, (1, 4, 1, 8)),
                    (kc, (1, 16, 1, 8)),
                    (vc, (1, 16, 1, 8)),
                    (mask, (4, 16)),
                ):
                    tensor.meta["val"] = fake_mode.from_tensor(torch.empty(sizes))
                if form == "masked_wrong_rank":
                    mask.meta["val"] = fake_mode.from_tensor(torch.empty(1, 4, 16))
                elif form == "masked_float_mask_half_query":
                    q.meta["val"] = fake_mode.from_tensor(
                        torch.empty(1, 4, 2, 8, dtype=torch.float16)
                    )
                elif form == "masked_half_mask_float_query":
                    mask.meta["val"] = fake_mode.from_tensor(
                        torch.empty(4, 16, dtype=torch.float16)
                    )
                elif form == "masked_noncontiguous":
                    mask.meta["val"] = fake_mode.from_tensor(torch.empty(16, 4).t())
                pos.meta["val"] = 0
                args = (
                    (q, kc, vc, pos)
                    if operator == "custom_sdpa"
                    else (q, k, v, kc, vc, pos, 4)
                )
                kwargs = {}
                if keywords:
                    kwargs = dict(
                        zip((arg.name for arg in target._schema.arguments), args)
                    )
                    args = ()
                if form != "omitted":
                    kwargs["is_causal"] = form in ("true_no_mask", "masked_true")
                if form.startswith("masked"):
                    kwargs["attn_mask"] = mask
                node = graph.call_function(target, args, kwargs)
                node.meta["val"] = fake_mode.from_tensor(torch.empty(1, 4, 2, 8))
                graph.output(node)
                expected = form in (
                    "true_no_mask",
                    "masked_false",
                    "masked_float_mask_half_query",
                )
                self.assertEqual(
                    get_op_features(target).are_node_inputs_supported_fn(node), expected
                )
                normalized = normalize_function(
                    target, node.args, node.kwargs, normalize_to_only_use_kwargs=True
                )
                self.assertIsNotNone(normalized)
                # Partition representations consume export-canonicalized inputs.
                node.args = tuple(
                    normalized.kwargs[arg.name] for arg in target._schema.arguments
                )
                node.kwargs = {}
                support = VulkanSupportedOperators(DEFAULT_TEXTURE_LIMITS, 1 << 30)
                self.assertEqual(support.is_node_supported({}, node), expected)
                if operator == "custom_sdpa":
                    self.assertFalse(KVCacheSDPAMatch(node).match_found)

    def test_normalizes_defaults_and_keywords(self) -> None:
        for update_keywords, form in product(
            (False, True), ("defaults", "positional", "masked_false", "keywords")
        ):
            with self.subTest(update_keywords=update_keywords, form=form):
                graph = torch.fx.Graph()
                query, key, value, key_cache, value_cache, position, mask = (
                    graph.placeholder(name)
                    for name in (
                        "query",
                        "key",
                        "value",
                        "key_cache",
                        "value_cache",
                        "position",
                        "mask",
                    )
                )
                query.meta["val"] = torch.empty(1, 4, 2, 8)
                mask.meta["val"] = torch.empty(4, 16)
                for projection, cache in ((key, key_cache), (value, value_cache)):
                    graph.call_function(
                        torch.ops.llama.update_cache.default,
                        args=() if update_keywords else (projection, cache, position),
                        kwargs=(
                            {"value": projection, "cache": cache, "start_pos": position}
                            if update_keywords
                            else {}
                        ),
                    )
                schema = torch.ops.llama.custom_sdpa.default._schema.arguments
                expected_mask = mask if form in ("masked_false", "keywords") else None
                expected_dropout = 0.0
                expected_causal = (
                    form == "positional"
                    if form != "defaults"
                    else schema[6].default_value
                )
                expected_scale = 0.25 if form != "defaults" else schema[7].default_value
                args = (query, key_cache, value_cache, position)
                kwargs = {}
                if form == "positional":
                    args += (
                        expected_mask,
                        expected_dropout,
                        expected_causal,
                        expected_scale,
                    )
                elif form == "masked_false":
                    kwargs = {
                        "attn_mask": mask,
                        "drpout_p": expected_dropout,
                        "is_causal": False,
                        "scale": expected_scale,
                    }
                elif form == "keywords":
                    args = ()
                    kwargs = {
                        "query": query,
                        "key": key_cache,
                        "value": value_cache,
                        "start_pos": position,
                        "attn_mask": mask,
                        "drpout_p": expected_dropout,
                        "is_causal": False,
                        "scale": expected_scale,
                    }
                attention = graph.call_function(
                    torch.ops.llama.custom_sdpa.default, args, kwargs
                )
                attention.meta["val"] = None
                graph.output(attention)
                match = KVCacheSDPAMatch(attention)
                if form == "defaults":
                    self.assertFalse(match.match_found)
                    continue
                self.assertTrue(match.match_found)
                self.assertIs(match.key_projection_node, key)
                self.assertIs(match.value_projection_node, value)
                self.assertIs(match.attn_mask_node, expected_mask)
                self.assertEqual(match.dropout_p_node, expected_dropout)
                self.assertEqual(match.is_causal_node, expected_causal)
                self.assertEqual(match.scale_node, expected_scale)
                module = torch.fx.GraphModule({}, graph)
                replace_custom_sdpa_with_causal_sdpa(None, module, match)
                replacement = next(
                    node
                    for node in graph.nodes
                    if node.target == torch.ops.llama.sdpa_with_kv_cache.default
                )
                self.assertEqual(
                    replacement.args[7:],
                    (expected_mask, expected_dropout, expected_causal, expected_scale),
                )
                graph.lint()

    def test_rejects_shared_kv_without_cache_updates(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k_cache = graph.placeholder("k_cache")
        v_cache = graph.placeholder("v_cache")
        start_pos = graph.placeholder("start_pos")
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, k_cache, v_cache, start_pos, None, 0.0, True, 1.0),
        )
        graph.output(custom_sdpa)

        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertFalse(match.match_found)

    def test_preserves_explicit_scale(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        k_cache = graph.placeholder("k_cache")
        v_cache = graph.placeholder("v_cache")
        start_pos = graph.placeholder("start_pos")
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(k, k_cache, start_pos),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(v, v_cache, start_pos),
        )
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, k_cache, v_cache, start_pos, None, 0.0, True, 1.0),
        )
        graph.output(custom_sdpa)

        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertTrue(match.match_found)
        self.assertEqual(match.scale_node, 1.0)

    def test_rejects_cache_shared_with_later_sdpa(self) -> None:
        graph = torch.fx.Graph()
        q_donor = graph.placeholder("q_donor")
        q_shared = graph.placeholder("q_shared")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        k_cache = graph.placeholder("k_cache")
        v_cache = graph.placeholder("v_cache")
        start_pos = graph.placeholder("start_pos")
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(k, k_cache, start_pos),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(v, v_cache, start_pos),
        )
        donor_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q_donor, k_cache, v_cache, start_pos, None, 0.0, True, 1.0),
        )
        shared_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q_shared, k_cache, v_cache, start_pos, None, 0.0, True, 1.0),
        )
        graph.output((donor_sdpa, shared_sdpa))

        match = KVCacheSDPAMatch(donor_sdpa)

        self.assertFalse(match.match_found)

    def test_rejects_live_cache_update_result(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        k_cache = graph.placeholder("k_cache")
        v_cache = graph.placeholder("v_cache")
        start_pos = graph.placeholder("start_pos")
        updated_k = graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(k, k_cache, start_pos),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(v, v_cache, start_pos),
        )
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, k_cache, v_cache, start_pos, None, 0.0, True, 1.0),
        )
        graph.output((custom_sdpa, updated_k))

        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertFalse(match.match_found)

    def test_rejects_cache_used_as_update_source(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        v = graph.placeholder("v")
        k_cache = graph.placeholder("k_cache")
        other_k_cache = graph.placeholder("other_k_cache")
        v_cache = graph.placeholder("v_cache")
        start_pos = graph.placeholder("start_pos")
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(k_cache, other_k_cache, start_pos),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(v, v_cache, start_pos),
        )
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, k_cache, v_cache, start_pos, None, 0.0, True, 1.0),
        )
        graph.output(custom_sdpa)

        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertFalse(match.match_found)

    def test_rejects_mismatched_cache_update_position(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        k_cache = graph.placeholder("k_cache")
        v_cache = graph.placeholder("v_cache")
        update_pos = graph.placeholder("update_pos")
        attention_pos = graph.placeholder("attention_pos")
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(k, k_cache, update_pos),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(v, v_cache, update_pos),
        )
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, k_cache, v_cache, attention_pos, None, 0.0, True, 1.0),
        )
        graph.output(custom_sdpa)

        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertFalse(match.match_found)

    def test_rejects_cache_updates_after_attention(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        k_cache = graph.placeholder("k_cache")
        v_cache = graph.placeholder("v_cache")
        start_pos = graph.placeholder("start_pos")
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, k_cache, v_cache, start_pos, None, 0.0, True, 1.0),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(k, k_cache, start_pos),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(v, v_cache, start_pos),
        )
        graph.output(custom_sdpa)

        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertFalse(match.match_found)

    def test_rejects_aliased_key_and_value_caches(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        projected = graph.placeholder("projected")
        cache = graph.placeholder("cache")
        start_pos = graph.placeholder("start_pos")
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(projected, cache, start_pos),
        )
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, cache, cache, start_pos, None, 0.0, True, 1.0),
        )
        graph.output(custom_sdpa)

        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertFalse(match.match_found)

    def test_rejects_cache_updated_from_itself(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        v = graph.placeholder("v")
        k_cache = graph.placeholder("k_cache")
        v_cache = graph.placeholder("v_cache")
        start_pos = graph.placeholder("start_pos")
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(k_cache, k_cache, start_pos),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(v, v_cache, start_pos),
        )
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, k_cache, v_cache, start_pos, None, 0.0, True, 1.0),
        )
        graph.output(custom_sdpa)

        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertFalse(match.match_found)

    def test_replacement_preserves_arguments_and_erases_updates(self) -> None:
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        k_cache = graph.placeholder("k_cache")
        v_cache = graph.placeholder("v_cache")
        start_pos = graph.placeholder("start_pos")
        scale = graph.placeholder("scale")
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(k, k_cache, start_pos),
        )
        graph.call_function(
            torch.ops.llama.update_cache.default,
            args=(v, v_cache, start_pos),
        )
        custom_sdpa = graph.call_function(
            torch.ops.llama.custom_sdpa.default,
            args=(q, k_cache, v_cache, start_pos, None, 0.0, True, scale),
        )
        custom_sdpa.meta["val"] = None
        graph.output(custom_sdpa)
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        match = KVCacheSDPAMatch(custom_sdpa)

        self.assertTrue(match.match_found)
        replace_custom_sdpa_with_causal_sdpa(None, graph_module, match)
        graph_module.graph.lint()

        fused_nodes = [
            node
            for node in graph_module.graph.nodes
            if node.target is torch.ops.llama.sdpa_with_kv_cache.default
        ]
        self.assertEqual(len(fused_nodes), 1)
        self.assertIs(fused_nodes[0].args[5], start_pos)
        self.assertIs(fused_nodes[0].args[10], scale)
        self.assertFalse(
            any(is_update_cache_node(node) for node in graph_module.graph.nodes)
        )
