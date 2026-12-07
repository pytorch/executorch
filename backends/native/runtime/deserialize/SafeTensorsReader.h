// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <executorch/backends/native/runtime/deserialize/ByteSpan.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>

namespace ptn {

// One tensor's entry in a safetensors index.
struct TensorEntry {
  ScalarType dtype = kFloat;
  std::vector<int64_t> sizes;
  // Byte range within the blob's data section, not the whole blob.
  size_t offset = 0;
  size_t nbytes = 0;
};

// Reader for the safetensors format:
//
//     [u64 header_len][JSON header][data section]
//
// The header maps a tensor name to its dtype, shape, and byte range within the
// data section. The reserved "__metadata__" member must be empty until the
// reader exposes metadata semantics.
//
// safetensors forbids holes in the data section, so a writer that aligns
// tensors fills each gap with a zero-filled U8 vector named with
// kPaddingPrefix. The reader skips those entries. An entry's absolute
// alignment within the file is whatever its writer chose, so consumers check
// it and copy bytes into any destination that requires stronger alignment.
class SafeTensorsReader {
 private:
  std::unordered_map<std::string, TensorEntry> entries_;
  std::vector<std::string> names_;
  size_t total_bytes_ = 0;

 public:
  static constexpr size_t kLengthPrefixSize = 8;
  static constexpr std::string_view kPaddingPrefix = "__padding__";

  // Parse `blob`'s index. Throws std::runtime_error if the blob is truncated,
  // the header is not a JSON object, a dtype has no ScalarType, or a byte range
  // is inconsistent with its dtype and shape.
  static SafeTensorsReader open(ByteSpan blob);

  // Decode the format's little-endian length prefix.
  static size_t header_size(ByteSpan prefix);

  // Parse a header without loading its data section.
  static SafeTensorsReader open_header(ByteSpan header, size_t data_size);

  // Entry for `name`, or nullptr when absent.
  const TensorEntry* find(const std::string& name) const;

  // Tensor names, in header order, excluding "__metadata__" and padding.
  const std::vector<std::string>& names() const {
    return names_;
  }

  // Total payload bytes across all entries but padding.
  size_t total_bytes() const;
};

} // namespace ptn
