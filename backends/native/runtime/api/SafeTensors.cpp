// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/api/SafeTensors.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <executorch/backends/native/runtime/deserialize/DeserializeError.h>
#include <executorch/backends/native/runtime/deserialize/Limits.h>
#include <executorch/backends/native/runtime/deserialize/SafeTensorsReader.h>

namespace ptn {

// cppcheck-suppress unusedFunction ; used by ApiTypesTest.cpp
OwnedTensor load_safetensor(std::string_view path, std::string_view name) {
  if (path.find('\0') != std::string_view::npos) {
    throw std::invalid_argument("safetensors path contains a null byte");
  }
  const std::string filename(path);
  if (!std::filesystem::is_regular_file(filename)) {
    throw std::runtime_error("cannot read safetensors file: " + filename);
  }
  std::ifstream file(filename, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("cannot open " + filename);
  }
  file.exceptions(std::ios::failbit | std::ios::badbit);
  const std::streamoff file_size = file.tellg();
  std::array<uint8_t, SafeTensorsReader::kLengthPrefixSize> prefix{};
  if (std::cmp_less(file_size, prefix.size())) {
    throw std::runtime_error(
        "safetensors: file is shorter than its length prefix");
  }
  if (std::cmp_greater(file_size, detail::kMaxPackageBytes) ||
      !std::in_range<size_t>(file_size) ||
      !std::in_range<std::streamsize>(file_size)) {
    throw ResourceLimitError("file exceeds size limit: " + filename);
  }
  const auto read = [&file](MutableByteSpan bytes) {
    if (!bytes.empty()) {
      file.read(
          reinterpret_cast<char*>(bytes.data()),
          static_cast<std::streamsize>(bytes.size()));
    }
  };
  file.seekg(0);
  read(prefix);
  const size_t header_size = SafeTensorsReader::header_size(prefix);
  if (header_size > detail::kMaxJsonBytes) {
    throw ResourceLimitError("safetensors: header exceeds size limit");
  }
  if (header_size > static_cast<size_t>(file_size) - prefix.size()) {
    throw std::runtime_error("safetensors: header length exceeds the file");
  }
  const size_t data_offset = prefix.size() + header_size;
  std::vector<uint8_t> header(header_size);
  read(header);
  const auto reader = SafeTensorsReader::open_header(
      header,
      static_cast<size_t>(file_size) - data_offset,
      SafeTensorsReader::Format::Standalone);
  const TensorEntry* entry = reader.find(std::string(name));
  if (entry == nullptr) {
    throw std::runtime_error(
        filename + ": expected a tensor named " + std::string(name));
  }
  file.seekg(static_cast<std::streamoff>(data_offset + entry->offset));
  OwnedTensor tensor{
      entry->dtype, entry->sizes, std::vector<uint8_t>(entry->nbytes)};
  read(tensor.data);
  return tensor;
}

} // namespace ptn
