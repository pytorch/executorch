/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/platform/runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace vkcompute;

template <typename T>
int run(
    const bool llm,
    const utils::StorageType storage,
    const vkapi::ScalarType dtype,
    const int sequence,
    const int context,
    const int dim,
    const int iterations,
    const int window) {
  constexpr int heads = 16;
  const int kv_heads = llm ? 4 : heads;
  ComputeGraph graph(GraphConfig{});
  const auto qs = llm ? std::vector<int64_t>{1, sequence, heads, dim}
                      : std::vector<int64_t>{1, heads, sequence, dim};
  const auto ks = llm ? std::vector<int64_t>{1, context, kv_heads, dim}
                      : std::vector<int64_t>{1, kv_heads, context, dim};
  const auto q = graph.add_input_tensor(qs, dtype, storage);
  const auto k = graph.add_input_tensor(ks, dtype, storage);
  const auto v = graph.add_input_tensor(ks, dtype, storage);
  const auto out = graph.add_tensor(qs, dtype, storage);
  IOValueRef mask{kDummyValueRef, kDummyValueRef};
  if (window > 0) {
    mask = graph.add_input_tensor({sequence, context}, dtype, storage);
  }
  if (llm) {
    VK_GET_OP_FN("llama.custom_sdpa.default")
    (graph,
     {q.value,
      k.value,
      v.value,
      graph.add_symint(context - sequence),
      mask.value,
      kDummyValueRef,
      graph.add_scalar<bool>(window == 0),
      kDummyValueRef,
      out});
  } else {
    VK_GET_OP_FN("et_vk.sdpa.default")
    (graph, {q.value, k.value, v.value, mask.value, kDummyValueRef, out});
  }
  const auto ostage = graph.set_output_tensor(out);
  graph.prepare();
  graph.prepack();
  const std::vector<T> queries(sequence * heads * dim, T(0));
  const std::vector<T> keys(context * kv_heads * dim, T(0));
  std::vector<T> values(keys.size());
  for (int c = 0; c < context; ++c) {
    for (int h = 0; h < kv_heads; ++h) {
      for (int d = 0; d < dim; ++d) {
        const int offset =
            llm ? (c * kv_heads + h) * dim + d : (h * context + c) * dim + d;
        values[offset] = T(float((c + h * 7 + d * 3) % 31 - 15) / 16);
      }
    }
  }
  graph.maybe_cast_and_copy_into_staging(
      q.staging, queries.data(), queries.size(), dtype);
  graph.maybe_cast_and_copy_into_staging(
      k.staging, keys.data(), keys.size(), dtype);
  graph.maybe_cast_and_copy_into_staging(
      v.staging, values.data(), values.size(), dtype);
  if (window > 0) {
    std::vector<T> bias(sequence * context, T(-INFINITY));
    for (int s = 0; s < sequence; ++s) {
      const int position = context - sequence + s;
      for (int c = std::max(0, position - window + 1); c <= position; ++c) {
        bias[s * context + c] = T(0);
      }
    }
    graph.maybe_cast_and_copy_into_staging(
        mask.staging, bias.data(), bias.size(), dtype);
  }
  for (int i = 0; i < 10; ++i) {
    graph.execute();
  }
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) {
    graph.execute();
  }
  const double elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count();
  std::vector<T> actual(queries.size());
  graph.maybe_cast_and_copy_from_staging(
      ostage, actual.data(), actual.size(), dtype);
  for (int s = 0; s < sequence; ++s) {
    const int end = llm || window > 0 ? context - sequence + s + 1 : context;
    const int begin = window > 0 ? std::max(0, end - window) : 0;
    for (int h = 0; h < heads; ++h) {
      for (int d = 0; d < dim; ++d) {
        double reference = 0.0;
        const int kv_head = h / (heads / kv_heads);
        for (int c = begin; c < end; ++c) {
          const int offset = llm ? (c * kv_heads + kv_head) * dim + d
                                 : (kv_head * context + c) * dim + d;
          reference += float(values[offset]);
        }
        reference /= end - begin;
        const int offset =
            llm ? (s * heads + h) * dim + d : (h * sequence + s) * dim + d;
        const float value = float(actual[offset]);
        if (!std::isfinite(value) || std::abs(value - reference) > 0.01) {
          std::cerr << "attention range check failed: " << value << " expected "
                    << reference << '\n';
          return 1;
        }
      }
    }
  }
  std::cout << "mean_execute_ms=" << elapsed / iterations
            << " iterations=" << iterations << " sequence=" << sequence
            << " context=" << context << " dim=" << dim << '\n';
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 9) {
    std::cerr
        << "usage: sdpa_bench llm|fused buffer|texture float|half sequence context dim iterations window\n";
    return 2;
  }
  const std::string mode(argv[1]), storage_name(argv[2]), dtype_name(argv[3]);
  const int sequence = std::atoi(argv[4]), context = std::atoi(argv[5]);
  const int dim = std::atoi(argv[6]), iterations = std::atoi(argv[7]),
            window = std::atoi(argv[8]);
  if ((mode != "llm" && mode != "fused") ||
      (storage_name != "buffer" && storage_name != "texture") ||
      (dtype_name != "float" && dtype_name != "half") || sequence <= 0 ||
      context < sequence || dim <= 0 || iterations <= 0 || window < 0) {
    return 2;
  }
  executorch::runtime::runtime_init();
  const auto storage =
      storage_name == "buffer" ? utils::kBuffer : utils::kTexture3D;
  return dtype_name == "half" ? run<executorch::aten::Half>(
                                    mode == "llm",
                                    storage,
                                    vkapi::kHalf,
                                    sequence,
                                    context,
                                    dim,
                                    iterations,
                                    window)
                              : run<float>(
                                    mode == "llm",
                                    storage,
                                    vkapi::kFloat,
                                    sequence,
                                    context,
                                    dim,
                                    iterations,
                                    window);
}
