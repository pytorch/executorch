load("@fbsource//tools/target_determinator/macros:ci.bzl", "ci")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "is_xplat", "runtime")

def define_common_targets():
    runtime.cxx_test(
        name = "cpu_engine_test",
        srcs = ["test_cpu_engine.cpp"],
        deps = [
            "//executorch/backends/cpu:cpu_reference",
            "//executorch/backends/native/runtime:native_graph_schema",
            "//executorch/backends/native/runtime:runtime",
            "//executorch/backends/native/runtime/api:api",
            "//executorch/backends/native/runtime/cpu:cpu_engine",
            "//executorch/backends/native/runtime/deserialize:package",
            "//executorch/backends/native/runtime/deserialize:package_test_data",
            "//executorch/extension/threadpool:threadpool",
            "//executorch/runtime/core/exec_aten:lib",
        ],
    )

    if is_xplat():
        return

    runtime.cxx_library(
        name = "cpu_engine_host",
        srcs = ["cpu_ptn_runner.cpp"],
        link_whole = True,
        visibility = ["//executorch/backends/native/test/..."],
        exported_deps = ["//executorch/backends/native/test/runtime:engine_host"],
        deps = ["//executorch/backends/native/runtime/cpu:cpu_engine"],
    )

    # cpu_sample_test_static_float judges the methods the CPU engine runs:
    # unquantized ones with static shapes.
    # TODO: run cpu_sample_test in CI once the engine runs quantized and
    # dynamic-shape methods.
    # Float samples the CPU engine cannot run yet, by gap. Each entry is a known
    # CPU-engine gap; remove it once the engine runs it. test/CMakeLists.txt
    # keeps the same list.
    cpu_engine_gaps = [
        # No linked CPU provider accepts aten.matmul.default with these batch shapes.
        "matmul_float.filterbank_singleton_batch_bf16",
        "matmul_float.filterbank_singleton_batch_f16",
        "matmul_float.filterbank_singleton_batch_f32",
        "matmul_float.matmul_leading_singletons_bf16",
        "matmul_float.matmul_leading_singletons_f16",
        "matmul_float.matmul_leading_singletons_f32",
        # No linked CPU provider accepts aten.scaled_dot_product_attention.default for these inputs.
        "sdpa_bias_float.f32_bias_bf16",
        "sdpa_bias_float.f32_bias_f16",
        "sdpa_bias_float.f32_bias_f32",
        "sdpa_bias_float.f32_bias_broadcast_bf16",
        "sdpa_bias_float.f32_bias_broadcast_f16",
        "sdpa_bias_float.f32_bias_broadcast_f32",
        "sdpa_bias_float.f32_bias_gqa_bf16",
        "sdpa_bias_float.f32_bias_gqa_f16",
        "sdpa_bias_float.f32_bias_gqa_f32",
        "sdpa_bias_float.f32_mask_unattended_rows_bf16",
        "sdpa_bias_float.f32_mask_unattended_rows_f16",
        "sdpa_bias_float.f32_mask_unattended_rows_f32",
        # No linked CPU provider accepts aten.matmul.default for these inputs.
        "sdpa_bias_float.relative_position_bias_bf16",
        "sdpa_bias_float.relative_position_bias_f16",
        "sdpa_bias_float.relative_position_bias_f32",
        # CPU engine: topk runtime error 33.
        "topk_float.all_bf16",
        "topk_float.all_f16",
        "topk_float.all_f32",
        "topk_float.nan_and_inf_largest_bf16",
        "topk_float.nan_and_inf_largest_f16",
        "topk_float.nan_and_inf_largest_f32",
        "topk_float.nan_and_inf_smallest_bf16",
        "topk_float.nan_and_inf_smallest_f16",
        "topk_float.nan_and_inf_smallest_f32",
        "topk_float.quantized_router_bf16",
        "topk_float.quantized_router_f16",
        "topk_float.quantized_router_f32",
        "topk_float.router_bf16",
        "topk_float.router_f16",
        "topk_float.router_f32",
        "topk_float.smallest_bf16",
        "topk_float.smallest_f16",
        "topk_float.smallest_f32",
        # CPU engine: mutable buffers are not supported.
        "gdn_float.quantized_layer_decode_f32",
        "gdn_float.quantized_layer_decode_restart_f32",
        "gdn_float.quantized_layer_decode_saved_state_f32",
        "gdn_float.quantized_layer_decode_wide_f32",
        # CPU engine: functionalize_aliases rejects the select.int view.
        "gdn_float.recurrent_qwen35_f32",
        "gdn_float.recurrent_small_f32",
        # CPU engine has no provider for aten.silu.default.
        "silu_float.activation_bf16",
        "silu_float.activation_f16",
        "silu_float.activation_f32",
        "moe_float.quantized_experts_top2_f32",
        "moe_float.quantized_experts_top8_f32",
        # CPU engine: functionalize_aliases rejects the expand view.
        "moe_float.quantized_experts_top1_f32",
        # CPU engine: provider selection fails (error 16).
        "moe_float.quantized_gemma4_block_f32",
        # CPU engine: execution fails (error 33).
        "moe_float.quantized_qwen35_block_f32",
        # CPU engine: provider selection fails (error 16).
        "gdn_float.native_rule_qwen35_1_f32",
        "gdn_float.native_rule_qwen35_64_f32",
        "gdn_float.native_rule_small_1_f32",
        "gdn_float.native_rule_small_8_f32",
        "gdn_float.native_rule_small_100_f32",
        "gdn_float.native_rule_snapshots_2_of_4_f32",
        "gdn_float.native_rule_snapshots_4_of_4_f32",
        "gdn_float.native_rule_snapshots_9_of_4_f32",
        # CPU engine: mutable buffers are not supported.
        "gdn_float.quantized_layer_native_decode_restart_f32",
        "gdn_float.quantized_layer_native_decode_wide_f32",
        "gdn_float.quantized_layer_native_prefill_8_f32",
        # CPU engine: mutable buffers are not supported.
        "index_put_float.last_rows_f32",
        "index_put_float.one_row_at_offset_f32",
        "index_put_float.rows_at_offset_f32",
        # CPU engine: functionalize_aliases rejects the unsqueeze view.
        "sdpa_float.causal_decode_d128_f32",
        "sdpa_float.causal_decode_d256_f32",
        "sdpa_float.causal_decode_d512_f32",
        "sdpa_float.causal_decode_d64_f32",
        "sdpa_float.causal_decode_gqa8_f32",
        "sdpa_float.causal_prefill_d128_f32",
        "sdpa_float.causal_prefill_d256_f32",
        "sdpa_float.causal_prefill_d512_f32",
        "sdpa_float.causal_prefill_d64_f32",
        "sdpa_float.causal_prefill_gqa1_f32",
        "sdpa_float.causal_prefill_gqa4_f32",
        "sdpa_float.causal_prefill_repeat_kv_f32",
        "sdpa_float.gemma_global_decode_256_keys_f32",
        "sdpa_float.gemma_global_decode_f32",
        "sdpa_float.gemma_global_prefill_f32",
        "sdpa_float.gemma_sliding_decode_f32",
        "sdpa_float.shared_masks_decode_f32",
        "sdpa_float.shared_masks_prefill_f32",
        "sdpa_float.sliding_decode_f32",
        "sdpa_float.sliding_prefill_f32",
        "sdpa_grouped_float.gqa6_d256_decode_f16",
        "sdpa_grouped_float.gqa6_d256_decode_f32",
        "sdpa_grouped_float.gqa6_d256_prefill_f16",
        "sdpa_grouped_float.gqa6_d256_prefill_f32",
        # CPU engine: provider selection fails (error 16).
        "rms_norm_float.hidden_5120_f32",
        "rms_norm_float.hidden_5120_weight_f32",
    ]
    static_float = ":".join(["*_float.*:-*.dynamic_*"] + cpu_engine_gaps)
    for name, flags, labels in [
        ("", [], ci.labels(ci.map(ci.skip_test()))),
        ("_static_float", ["--gtest_filter=" + static_float], []),
    ]:
        runtime.cxx_test(
            name = "cpu_sample_test" + name,
            args = ["--packages=$(location //executorch/backends/native/test/samples:op_samples)"] + flags,
            labels = labels,
            test_main = "//executorch/backends/native/test/samples:sample_test_main",
            deps = [":cpu_engine_host"],
        )
