// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/deserialize/SafeTensorsReader.h>

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

#include <executorch/backends/native/runtime/deserialize/CheckedMath.h>
#include <executorch/backends/native/runtime/deserialize/DeserializeError.h>
#include <executorch/backends/native/runtime/deserialize/Json.h>
#include <executorch/backends/native/runtime/deserialize/Limits.h>

namespace ptn {
namespace {

// Reserved header member holding free-form string metadata, not a tensor.
constexpr std::string_view kMetadataKey = "__metadata__";
struct DtypeCode {
  std::string_view code;
  uint64_t bits;
  std::optional<ScalarType> scalar_type = std::nullopt;
};

constexpr auto kDtypeCodes = std::to_array<DtypeCode>({
    {"F64", 64, kDouble}, {"F32", 32, kFloat},
    {"F16", 16, kHalf},   {"BF16", 16, kBFloat16},
    {"I64", 64, kLong},   {"I32", 32, kInt},
    {"I16", 16, kShort},  {"I8", 8, kChar},
    {"U8", 8, kByte},     {"BOOL", 8, kBool},
    {"U16", 16, kUInt16}, {"U32", 32, kUInt32},
    {"U64", 64, kUInt64}, {"F4", 4},
    {"F6_E2M3", 6},       {"F6_E3M2", 6},
    {"F8_E5M2", 8},       {"F8_E4M3", 8},
    {"F8_E8M0", 8},       {"F8_E4M3FNUZ", 8},
    {"F8_E5M2FNUZ", 8},   {"C64", 64},
});

const DtypeCode& dtype_of(
    std::string_view code,
    SafeTensorsReader::Format format) {
  const auto it = std::ranges::find(kDtypeCodes, code, &DtypeCode::code);
  if (it == kDtypeCodes.end() ||
      (format == SafeTensorsReader::Format::PackageWeights &&
       !it->scalar_type)) {
    throw std::runtime_error(
        "safetensors: unsupported dtype code: " + std::string(code));
  }
  return *it;
}

const Json& required_member(
    const Json& entry,
    std::string_view key,
    const std::string& name) {
  const auto value = entry.find(key);
  if (value == entry.end()) {
    std::string message = "safetensors: entry '";
    message += name;
    message += "' has no '";
    message += key;
    message += "'";
    throw std::runtime_error(message);
  }
  return value.value();
}

std::vector<int64_t> read_sizes(const Json& shape, const std::string& name) {
  if (!shape.is_array()) {
    throw std::runtime_error(
        "safetensors: entry '" + name + "' shape is not an array");
  }
  if (shape.size() > detail::kMaxTensorRank) {
    throw ResourceLimitError(
        "safetensors: entry '" + name + "' exceeds tensor rank limit");
  }
  std::vector<int64_t> sizes;
  sizes.reserve(shape.size());
  for (const Json& dim : shape) {
    if (!dim.is_number_unsigned()) {
      throw std::runtime_error(
          "safetensors: entry '" + name +
          "' has a dimension that is not a non-negative integer");
    }
    const uint64_t value = dim.get<uint64_t>();
    if (value > detail::kMaxTensorDimension) {
      throw ResourceLimitError(
          "safetensors: entry '" + name + "' exceeds dimension limit");
    }
    sizes.push_back(static_cast<int64_t>(value));
  }
  return sizes;
}

// Element count of `sizes`, rejecting an overflowing product. A rank-0 shape is
// a scalar, whose element count is 1.
uint64_t numel_of(const std::vector<int64_t>& sizes, const std::string& name) {
  uint64_t numel = 1;
  for (const int64_t dim : sizes) {
    if (dim < 0) {
      throw std::runtime_error(
          "safetensors: entry '" + name + "' has a negative dimension");
    }
    if (!detail::checked_mul(numel, static_cast<uint64_t>(dim), numel)) {
      throw ResourceLimitError(
          "safetensors: entry '" + name + "' element count overflows");
    }
  }
  return numel;
}

} // namespace

size_t SafeTensorsReader::header_size(ByteSpan prefix) {
  if (prefix.size() < kLengthPrefixSize) {
    throw std::runtime_error(
        "safetensors: blob is shorter than its length prefix");
  }
  uint64_t size = 0;
  for (size_t i = 0; i < kLengthPrefixSize; ++i) {
    size |= static_cast<uint64_t>(prefix[i]) << (8 * i);
  }
  if (size > std::numeric_limits<size_t>::max()) {
    throw std::runtime_error("safetensors: header is too large");
  }
  return static_cast<size_t>(size);
}

SafeTensorsReader SafeTensorsReader::open(ByteSpan blob, Format format) {
  const size_t header_len = header_size(blob);
  if (header_len > detail::kMaxJsonBytes) {
    throw ResourceLimitError("safetensors: header exceeds size limit");
  }
  if (header_len > blob.size() - kLengthPrefixSize) {
    throw std::runtime_error("safetensors: header length exceeds the blob");
  }
  const ByteSpan header =
      blob.subspan(kLengthPrefixSize, static_cast<size_t>(header_len));
  return open_header(
      header,
      blob.size() - kLengthPrefixSize - static_cast<size_t>(header_len),
      format);
}

SafeTensorsReader SafeTensorsReader::open_header(
    ByteSpan header_bytes,
    size_t data_size,
    Format format) {
  if (header_bytes.size() > detail::kMaxJsonBytes) {
    throw ResourceLimitError("safetensors: header exceeds size limit");
  }
  const std::string_view header_text(
      reinterpret_cast<const char*>(header_bytes.data()), header_bytes.size());
  Json header;
  try {
    header = parse_json(header_text);
  } catch (const Json::exception& error) {
    throw std::runtime_error(
        "safetensors: invalid JSON header: " + std::string(error.what()));
  }
  if (!header.is_object()) {
    throw std::runtime_error("safetensors: header is not a JSON object");
  }
  if (header.size() > detail::kMaxTensorCount) {
    throw ResourceLimitError("safetensors: tensor count exceeds limit");
  }

  SafeTensorsReader out;
  std::vector<std::pair<size_t, size_t>> ranges;
  ranges.reserve(header.size());

  for (auto member = header.begin(); member != header.end(); ++member) {
    const std::string& name = member.key();
    if (name == kMetadataKey) {
      const Json& metadata = member.value();
      if (!metadata.is_object()) {
        throw std::runtime_error("safetensors: __metadata__ is not an object");
      }
      if (format == Format::PackageWeights && !metadata.empty()) {
        throw std::runtime_error(
            "safetensors: package weights require empty __metadata__");
      }
      for (auto item = metadata.begin(); item != metadata.end(); ++item) {
        if (!item.value().is_string()) {
          throw std::runtime_error(
              "safetensors: __metadata__ '" + item.key() + "' is not a string");
        }
      }
      continue;
    }
    const Json& entry = member.value();
    if (!entry.is_object()) {
      throw std::runtime_error(
          "safetensors: entry '" + name + "' is not an object");
    }

    const Json& code = required_member(entry, "dtype", name);
    if (!code.is_string()) {
      throw std::runtime_error(
          "safetensors: entry '" + name + "' dtype is not a string");
    }
    const DtypeCode& dtype =
        dtype_of(code.get_ref<const std::string&>(), format);
    auto sizes = read_sizes(required_member(entry, "shape", name), name);

    const Json& range = required_member(entry, "data_offsets", name);
    if (!range.is_array() || range.size() != 2) {
      throw std::runtime_error(
          "safetensors: entry '" + name + "' data_offsets is not a pair");
    }
    if (!range[0].is_number_unsigned() || !range[1].is_number_unsigned()) {
      throw std::runtime_error(
          "safetensors: entry '" + name +
          "' data_offsets contains a value that is not a non-negative integer");
    }
    const uint64_t begin = range[0].get<uint64_t>();
    const uint64_t end = range[1].get<uint64_t>();
    if (begin > end || end > data_size ||
        end > std::numeric_limits<size_t>::max()) {
      throw std::runtime_error(
          "safetensors: entry '" + name +
          "' byte range is outside the data section");
    }
    const size_t offset = static_cast<size_t>(begin);
    const size_t nbytes = static_cast<size_t>(end - begin);

    // The payload must be exactly as large as its dtype and shape imply.
    // Without this, a short entry becomes an out-of-bounds read in whatever
    // consumes it, sized from the metadata rather than the bytes.
    uint64_t bits = 0;
    if (!detail::checked_mul(numel_of(sizes, name), dtype.bits, bits)) {
      throw ResourceLimitError(
          "safetensors: entry '" + name + "' byte size overflows");
    }
    if (bits % 8 != 0) {
      throw std::runtime_error(
          "safetensors: entry '" + name +
          "' does not occupy a whole number of bytes");
    }
    if (nbytes != bits / 8) {
      throw std::runtime_error(
          "safetensors: entry '" + name + "' holds " + std::to_string(nbytes) +
          " bytes but its dtype and shape need " + std::to_string(bits / 8));
    }

    ranges.emplace_back(offset, static_cast<size_t>(end));
    if (format == Format::PackageWeights && name.starts_with(kPaddingPrefix)) {
      if (dtype.scalar_type != kByte || sizes.size() != 1) {
        throw std::runtime_error(
            "safetensors: padding entry '" + name + "' is not a U8 vector");
      }
      continue;
    }

    if (!detail::checked_add(out.total_bytes_, nbytes, out.total_bytes_)) {
      throw ResourceLimitError("safetensors: total payload size overflows");
    }
    if (out.total_bytes_ > detail::kMaxConstantBytes) {
      throw ResourceLimitError("safetensors: total payload exceeds size limit");
    }
    if (dtype.scalar_type) {
      out.entries_.emplace(
          name,
          TensorEntry{*dtype.scalar_type, std::move(sizes), offset, nbytes});
    } else {
      out.entries_.emplace(name, dtype.code);
    }
    out.names_.push_back(name);
  }

  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i - 1].second > ranges[i].first) {
      throw std::runtime_error("safetensors: tensor byte ranges overlap");
    }
  }
  if (format == Format::Standalone && out.total_bytes_ != data_size) {
    throw std::runtime_error(
        "safetensors: tensor ranges do not cover the data section");
  }

  return out;
}

const TensorEntry* SafeTensorsReader::find(const std::string& name) const {
  const auto it = entries_.find(name);
  if (it == entries_.end()) {
    return nullptr;
  }
  if (const auto* entry = std::get_if<TensorEntry>(&it->second)) {
    return entry;
  }
  throw std::runtime_error(
      "safetensors: unsupported dtype code: " +
      std::string(std::get<std::string_view>(it->second)));
}

size_t SafeTensorsReader::total_bytes() const {
  return total_bytes_;
}

} // namespace ptn
