/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/named_data_map/merged_data_map.h>
#include <executorch/runtime/core/data_loader.h>

#include <unordered_map>
#include <vector>

using executorch::ET_RUNTIME_NAMESPACE::NamedDataMap;
using executorch::ET_RUNTIME_NAMESPACE::TensorLayout;
using executorch::runtime::Error;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Result;
using executorch::runtime::Span;
using std::string_view;

namespace executorch::extension {
namespace ET_MERGED_DATA_MAP_NAMESPACE {
/*static*/ Result<MergedDataMap> MergedDataMap::load(
    Span<const NamedDataMap*> named_data_maps) {
  std::vector<const NamedDataMap*> valid_data_maps;
  for (auto i : c10::irange(named_data_maps.size())) {
    if (named_data_maps[i] != nullptr &&
        named_data_maps[i]->get_num_keys().get() > 0) {
      valid_data_maps.push_back(named_data_maps[i]);
    }
  }
  ET_CHECK_OR_RETURN_ERROR(
      !valid_data_maps.empty(),
      InvalidArgument,
      "No non-empty named data maps provided to merge");

  // Check for duplicate keys.
  KeyToMapIndex key_to_map_index;
  for (const uint32_t i : c10::irange(valid_data_maps.size())) {
    const auto cur_map = valid_data_maps[i];
    uint32_t num_keys = cur_map->get_num_keys().get();
    for (auto j : c10::irange(num_keys)) {
      const auto cur_key = cur_map->get_key(j).get();
      const auto [it, inserted] = key_to_map_index.emplace(cur_key, i);
      ET_CHECK_OR_RETURN_ERROR(
          inserted,
          InvalidArgument,
          "Duplicate key %s in named data maps at index %" PRIu32
          " and %" PRIu32,
          cur_key,
          it->second,
          i);
    }
  }
  return MergedDataMap(std::move(valid_data_maps), std::move(key_to_map_index));
}

ET_NODISCARD Result<const TensorLayout> MergedDataMap::get_tensor_layout(
    string_view key) const {
  const auto it = key_to_map_index_.find(key);
  if (it == key_to_map_index_.end()) {
    ET_LOG(
        Debug,
        "Key %.*s not found in named data maps.",
        static_cast<int>(key.size()),
        key.data());
    return Error::NotFound;
  }
  return named_data_maps_.at(it->second)->get_tensor_layout(key);
}

ET_NODISCARD
Result<FreeableBuffer> MergedDataMap::get_data(string_view key) const {
  const auto it = key_to_map_index_.find(key);
  if (it == key_to_map_index_.end()) {
    ET_LOG(
        Debug,
        "Key %.*s not found in named data maps.",
        static_cast<int>(key.size()),
        key.data());
    return Error::NotFound;
  }
  return named_data_maps_.at(it->second)->get_data(key);
}

ET_NODISCARD Error MergedDataMap::load_data_into(
    string_view key,
    void* buffer,
    size_t size) const {
  const auto it = key_to_map_index_.find(key);
  ET_CHECK_OR_RETURN_ERROR(
      it != key_to_map_index_.end(),
      NotFound,
      "Key %.*s not found in named data maps",
      static_cast<int>(key.size()),
      key.data());
  return named_data_maps_.at(it->second)->load_data_into(key, buffer, size);
}

ET_NODISCARD Result<uint32_t> MergedDataMap::get_num_keys() const {
  return key_to_map_index_.size();
}

ET_NODISCARD Result<const char*> MergedDataMap::get_key(uint32_t index) const {
  uint32_t total_num_keys = get_num_keys().get();
  ET_CHECK_OR_RETURN_ERROR(
      index < total_num_keys,
      InvalidArgument,
      "Index %" PRIu32 " out of range of size %" PRIu32,
      index,
      total_num_keys);
  for (auto i : c10::irange(named_data_maps_.size())) {
    auto num_keys = named_data_maps_[i]->get_num_keys().get();
    if (index < num_keys) {
      return named_data_maps_[i]->get_key(index);
    }
    index -= num_keys;
  }
  // Shouldn't reach here.
  return Error::Internal;
}

ET_NODISCARD Error MergedDataMap::replace_data(
    Span<const Data> data,
    executorch::runtime::MemoryAllocator* temp_allocator) const {
  if (data.empty()) {
    return Error::Ok;
  }
  const NamedDataMap* target = nullptr;
  for (const auto& replacement : data) {
    const auto it = key_to_map_index_.find(std::string(replacement.key));
    ET_CHECK_OR_RETURN_ERROR(
        it != key_to_map_index_.end(),
        NotFound,
        "Named data key %.*s was not found",
        static_cast<int>(replacement.key.size()),
        replacement.key.data());
    const NamedDataMap* owner = named_data_maps_[it->second];
    ET_CHECK_OR_RETURN_ERROR(
        target == nullptr || target == owner,
        NotSupported,
        "A replacement cannot span multiple named data sources");
    target = owner;
  }
  return target->replace_data(data, temp_allocator);
}

} // namespace ET_MERGED_DATA_MAP_NAMESPACE
} // namespace executorch::extension
