/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/apple/metal/runtime/ops/common.h>

#include <algorithm>
#include <numeric>

namespace executorch {
namespace backends {
namespace metal {

std::unordered_map<GraphCacheKey, CachedGraph, GraphCacheKeyHash> graph_cache;
CacheStats cache_stats;

id<MTLBuffer> get_mtl_buffer(Tensor* tensor, const char* op_name, const char* tensor_name) {
  void* data_ptr = tensor->mutable_data_ptr();
  auto it = ptr_to_mtl_buffer.find(data_ptr);
  if (it == ptr_to_mtl_buffer.end()) {
    ET_LOG(Error, "%s: %s tensor not found in Metal buffer mapping", op_name, tensor_name);
    throw std::runtime_error(std::string(tensor_name) + " tensor not found in Metal buffer mapping");
  }
  return it->second;
}

id<MTLBuffer> allocate_mtl_buffer(void** data_ptr, size_t size_bytes) {
  AOTITorchError malloc_err = aoti_torch_mps_malloc(data_ptr, size_bytes);
  if (malloc_err != Error::Ok) {
    ET_LOG(Error, "allocate_and_register_mtl_buffer: Failed to allocate Metal buffer via aoti_torch_mps_malloc");
    throw std::runtime_error("Failed to allocate output Metal buffer");
  }

  auto it = ptr_to_mtl_buffer.find(*data_ptr);
  if (it == ptr_to_mtl_buffer.end()) {
    ET_LOG(Error, "allocate_and_register_mtl_buffer: aoti_torch_mps_malloc did not register buffer in map");
    throw std::runtime_error("Failed to look up allocated Metal buffer");
  }
  return it->second;
}

std::vector<int64_t> get_memory_order(const Tensor& tensor) {
  if (is_row_major_dense(tensor)) {
    // A dimension of size one can have any place in the dim order. Row-major
    // tensors get one order whatever it is, and so one cached graph.
    std::vector<int64_t> order(tensor.dim());
    std::iota(order.begin(), order.end(), 0);
    return order;
  }
  const auto dim_order = tensor.dim_order();
  return std::vector<int64_t>(dim_order.begin(), dim_order.end());
}

NSArray<NSNumber*>* get_memory_shape(
    const Tensor& tensor,
    const std::vector<int64_t>& memory_order) {
  NSMutableArray<NSNumber*>* shape = [NSMutableArray arrayWithCapacity:memory_order.size()];
  for (int64_t d : memory_order) {
    [shape addObject:@(tensor.sizes()[d])];
  }
  return shape;
}

MPSGraphTensor* permute_to_logical_shape(
    MPSGraph* graph,
    MPSGraphTensor* input,
    std::vector<int64_t> memory_order) {
  // Swaps pairs of dimensions: transposeTensor:permutation: needs macOS 13.
  for (size_t i = 0; i < memory_order.size(); ++i) {
    const size_t from = std::find(memory_order.begin(), memory_order.end(), (int64_t)i) -
        memory_order.begin();
    if (from != i) {
      input = [graph transposeTensor:input dimension:i withDimension:from name:nil];
      std::swap(memory_order[i], memory_order[from]);
    }
  }
  return input;
}

} // namespace metal
} // namespace backends
} // namespace executorch
