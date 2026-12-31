/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/flat_tensor/flat_tensor_data_map.h>

#include <c10/util/safe_numerics.h>

#include <executorch/extension/flat_tensor/serialize/flat_tensor_generated.h>
#include <executorch/extension/flat_tensor/serialize/flat_tensor_header.h>

#include <executorch/runtime/core/data_loader.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/core/freeable_buffer.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/core/span.h>
#include <executorch/runtime/platform/compiler.h>

#include <cinttypes>

using executorch::runtime::Error;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Result;
using executorch::runtime::Span;

using executorch::aten::ScalarType;
using executorch::ET_RUNTIME_NAMESPACE::TensorLayout;
using executorch::runtime::DataLoader;

namespace executorch {
namespace extension {

namespace {
/**
 * FlatTensor data must be aligned to this value to properly parse it. Must be a
 * power of 2. Note that max_align_t is the alignment that malloc() and new
 * guarantee.
 */
constexpr size_t kMinimumAlignment = alignof(std::max_align_t);

bool is_aligned(const void* data) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(data);
  return addr % kMinimumAlignment == 0;
}

Result<const flat_tensor_flatbuffer::NamedData*> get_named_data(
    std::string_view key,
    const flatbuffers::Vector<
        flatbuffers::Offset<flat_tensor_flatbuffer::NamedData>>* named_data,
    const flatbuffers::Vector<
        flatbuffers::Offset<flat_tensor_flatbuffer::DataSegment>>* segments,
    uint64_t segment_data_size) {
  // Linear search by name.
  if (named_data == nullptr) {
    return Error::NotFound;
  }
  if (segments == nullptr) {
    return Error::InvalidExternalData;
  }
  for (flatbuffers::uoffset_t i = 0; i < named_data->size(); ++i) {
    const auto* entry = named_data->Get(i);
    if (key.size() == entry->key()->size() &&
        std::strncmp(entry->key()->c_str(), key.data(), entry->key()->size()) ==
            0) {
      // Validate the named_data.
      const flatbuffers::uoffset_t segment_index = entry->segment_index();
      ET_CHECK_OR_RETURN_ERROR(
          segment_index < segments->size(),
          InvalidExternalData,
          "Segment index %zu for key %.*s is out of bounds for segment size %" PRIu32
          ". Malformed PTD file.",
          static_cast<size_t>(segment_index),
          static_cast<int>(key.size()),
          key.data(),
          segments->size());
      // Validate the segment.
      uint64_t seg_end = 0;
      ET_CHECK_OR_RETURN_ERROR(
          !c10::add_overflows(
              static_cast<uint64_t>(segments->Get(segment_index)->offset()),
              static_cast<uint64_t>(segments->Get(segment_index)->size()),
              &seg_end) &&
              seg_end <= segment_data_size,
          InvalidExternalData,
          "Segment offset %" PRIu64 " + size %" PRIu64
          " exceeds segment_data_size %" PRIu64 "; malformed PTD file.",
          segments->Get(segment_index)->offset(),
          segments->Get(segment_index)->size(),
          segment_data_size);
      return entry;
    }
  }
  return Error::NotFound;
}

Result<uint64_t> get_segment_end_offset(const FlatTensorHeader& header) {
  uint64_t segment_end_offset = 0;
  ET_CHECK_OR_RETURN_ERROR(
      !c10::add_overflows(
          header.segment_base_offset,
          header.segment_data_size,
          &segment_end_offset),
      InvalidExternalData,
      "segment_base_offset %" PRIu64 " + segment_data_size %" PRIu64
      " overflows uint64_t; malformed PTD file.",
      header.segment_base_offset,
      header.segment_data_size);
  return segment_end_offset;
}

Result<uint64_t> get_absolute_segment_offset(
    const FlatTensorHeader& header,
    uint64_t segment_offset) {
  uint64_t absolute_offset = 0;
  ET_CHECK_OR_RETURN_ERROR(
      !c10::add_overflows(
          header.segment_base_offset, segment_offset, &absolute_offset),
      InvalidExternalData,
      "segment_base_offset %" PRIu64 " + segment offset %" PRIu64
      " overflows uint64_t; malformed PTD file.",
      header.segment_base_offset,
      segment_offset);
  return absolute_offset;
}

Result<const TensorLayout> create_tensor_layout(
    const flat_tensor_flatbuffer::TensorLayout* tensor_layout) {
  ScalarType scalar_type =
      static_cast<ScalarType>(tensor_layout->scalar_type());
  const int dim = tensor_layout->sizes()->size();
  const auto serialized_sizes = tensor_layout->sizes()->data();
  const auto serialized_dim_order = tensor_layout->dim_order()->data();
  return TensorLayout::create(
      Span<const int32_t>(serialized_sizes, dim),
      Span<const uint8_t>(serialized_dim_order, dim),
      scalar_type);
}

} // namespace

ET_NODISCARD Result<const TensorLayout> FlatTensorDataMap::get_tensor_layout(
    std::string_view key) const {
  Result<uint64_t> segment_end_offset = get_segment_end_offset(header_);
  if (!segment_end_offset.ok()) {
    return segment_end_offset.error();
  }
  Result<const flat_tensor_flatbuffer::NamedData*> named_data = get_named_data(
      key,
      flat_tensor_->named_data(),
      flat_tensor_->segments(),
      header_.segment_data_size);
  if (!named_data.ok()) {
    return named_data.error();
  }
  return create_tensor_layout(named_data.get()->tensor_layout());
}

ET_NODISCARD Result<FreeableBuffer> FlatTensorDataMap::get_data(
    std::string_view key) const {
  Result<uint64_t> segment_end_offset = get_segment_end_offset(header_);
  if (!segment_end_offset.ok()) {
    return segment_end_offset.error();
  }
  Result<const flat_tensor_flatbuffer::NamedData*> named_data = get_named_data(
      key,
      flat_tensor_->named_data(),
      flat_tensor_->segments(),
      header_.segment_data_size);
  if (!named_data.ok()) {
    return named_data.error();
  }

  uint32_t segment_index = named_data.get()->segment_index();
  uint64_t segment_offset =
      flat_tensor_->segments()->Get(segment_index)->offset();
  uint64_t segment_size = flat_tensor_->segments()->Get(segment_index)->size();

  Result<uint64_t> absolute_offset =
      get_absolute_segment_offset(header_, segment_offset);
  if (!absolute_offset.ok()) {
    return absolute_offset.error();
  }
  return loader_->load_at_offset(
      absolute_offset.get(),
      segment_size,
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Constant));
}

ET_NODISCARD Error FlatTensorDataMap::load_data_into(
    ET_UNUSED std::string_view key,
    ET_UNUSED void* buffer,
    ET_UNUSED size_t size) const {
  Result<uint64_t> segment_end_offset = get_segment_end_offset(header_);
  if (!segment_end_offset.ok()) {
    return segment_end_offset.error();
  }
  Result<const flat_tensor_flatbuffer::NamedData*> named_data = get_named_data(
      key,
      flat_tensor_->named_data(),
      flat_tensor_->segments(),
      header_.segment_data_size);
  if (!named_data.ok()) {
    return named_data.error();
  }

  uint32_t segment_index = named_data.get()->segment_index();
  uint64_t segment_offset =
      flat_tensor_->segments()->Get(segment_index)->offset();
  uint64_t segment_size = flat_tensor_->segments()->Get(segment_index)->size();

  Result<uint64_t> absolute_offset =
      get_absolute_segment_offset(header_, segment_offset);
  if (!absolute_offset.ok()) {
    return absolute_offset.error();
  }

  Result<const TensorLayout> tensor_layout =
      create_tensor_layout(named_data.get()->tensor_layout());

  if (!tensor_layout.ok()) {
    return tensor_layout.error();
  }

  ET_CHECK_OR_RETURN_ERROR(
      size <= tensor_layout.get().nbytes(),
      InvalidArgument,
      "Requested size %zu exceeds tensor size %zu",
      size,
      tensor_layout.get().nbytes());
  ET_CHECK_OR_RETURN_ERROR(
      static_cast<uint64_t>(size) <= segment_size,
      InvalidExternalData,
      "Requested size %zu exceeds segment size %" PRIu64,
      size,
      segment_size);

  // Load mutable data.
  DataLoader::SegmentInfo info = DataLoader::SegmentInfo(
      DataLoader::SegmentInfo::Type::Mutable, 0, nullptr);
  return loader_->load_into_at_offset(
      absolute_offset.get(), size, info, buffer);
}

ET_NODISCARD Result<uint32_t> FlatTensorDataMap::get_num_keys() const {
  return flat_tensor_->named_data()->size();
}

ET_NODISCARD Result<const char*> FlatTensorDataMap::get_key(
    uint32_t index) const {
  const auto* named_data = flat_tensor_->named_data();
  ET_CHECK_OR_RETURN_ERROR(
      index < named_data->size(),
      InvalidArgument,
      "Index %" PRIu32 " out of range of size %" PRIu32,
      index,
      named_data->size());
  return named_data->Get(index)->key()->c_str();
}

/* static */ Result<FlatTensorDataMap> FlatTensorDataMap::load(
    DataLoader* loader) {
  // Check header.
  Result<FreeableBuffer> header = loader->load_at_offset(
      /*offset=*/0,
      FlatTensorHeader::kNumHeadBytes,
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
  if (!header.ok()) {
    // Asked only after a failed read, since some loaders learn their size on
    // their first read.
    const Result<uint64_t> size = loader->source_size();
    if (size.ok() && size.get() < FlatTensorHeader::kNumHeadBytes) {
      ET_LOG(
          Error,
          "FlatTensor data of %" PRIu64
          " bytes is shorter than the %zu bytes read for its header",
          size.get(),
          FlatTensorHeader::kNumHeadBytes);
      return Error::InvalidExternalData;
    }
    ET_LOG(Error, "Failed to load header.");
    return header.error();
  }
  Result<FlatTensorHeader> fh =
      FlatTensorHeader::Parse(header->data(), header->size());

  ET_CHECK_OR_RETURN_ERROR(
      fh.ok(),
      InvalidExternalData,
      "Failed to parse FlatTensor header with error code %" PRIu32
      ". File may be corrupt.",
      static_cast<uint32_t>(fh.error()));

  Result<uint64_t> expected_size = get_segment_end_offset(fh.get());
  if (!expected_size.ok()) {
    return expected_size.error();
  }
  Result<uint64_t> actual_size = loader->source_size();
  if (!actual_size.ok()) {
    return actual_size.error();
  }
  ET_CHECK_OR_RETURN_ERROR(
      expected_size.get() <= actual_size.get(),
      InvalidExternalData,
      "File size is too small; file may be corrupted or truncated. Expected %" PRIu64
      " from flat_tensor header, received %" PRIu64 " from data loader",
      expected_size.get(),
      actual_size.get());

  uint64_t flat_tensor_data_size = 0;
  ET_CHECK_OR_RETURN_ERROR(
      !c10::add_overflows(
          fh->flatbuffer_offset, fh->flatbuffer_size, &flat_tensor_data_size),
      InvalidExternalData,
      "flatbuffer_offset %" PRIu64 " + flatbuffer_size %" PRIu64
      " overflows uint64_t; malformed PTD file.",
      fh->flatbuffer_offset,
      fh->flatbuffer_size);
  ET_CHECK_OR_RETURN_ERROR(
      flat_tensor_data_size <= actual_size.get(),
      InvalidExternalData,
      "FlatTensor flatbuffer ends at %" PRIu64 ", past the %" PRIu64
      " bytes of data",
      flat_tensor_data_size,
      actual_size.get());
  // Load flatbuffer data as a segment.
  Result<FreeableBuffer> flat_tensor_data = loader->load_at_offset(
      /*offset=*/0,
      flat_tensor_data_size,
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
  if (!flat_tensor_data.ok()) {
    ET_LOG(Error, "Failed to load flat_tensor data.");
    return flat_tensor_data.error();
  }

  // Minimum size: root offset + file identifier, i.e. the flatbuffer header
  // before the FlatTensor header begins. Checked before the identifier is
  // read, and it keeps the root offset bound below from underflowing.
  constexpr size_t kMinBufferSize = FlatTensorHeader::kHeaderOffset;
  ET_CHECK_OR_RETURN_ERROR(
      flat_tensor_data->size() >= kMinBufferSize,
      InvalidExternalData,
      "FlatTensor data size %zu is too small (minimum %zu)",
      flat_tensor_data->size(),
      kMinBufferSize);

  // Make sure magic matches.
  if (!flat_tensor_flatbuffer::FlatTensorBufferHasIdentifier(
          flat_tensor_data->data())) {
    ET_LOG(
        Error,
        "FlatTensor identifier '%.4s' != expected '%.4s'",
        flatbuffers::GetBufferIdentifier(flat_tensor_data->data()),
        flat_tensor_flatbuffer::FlatTensorIdentifier());
    return Error::InvalidExternalData;
  }

  // The flatbuffer data must start at an aligned address to ensure internal
  // alignment of flatbuffer fields.
  ET_CHECK_OR_RETURN_ERROR(
      is_aligned(flat_tensor_data->data()),
      InvalidArgument,
      "FlatTensor data 0x%p must be aligned to %zu",
      flat_tensor_data->data(),
      kMinimumAlignment);

  // Verify that the root table offset is within bounds before dereferencing it.
  // GetFlatTensor() below reads the root offset from the first bytes of the
  // buffer and returns a pointer at buf + root_offset; reading any field then
  // walks that table's vtable. Nothing here runs full flatbuffer verification,
  // so a corrupt offset would otherwise let version()/named_data()/segments()
  // dereference memory outside the buffer.
  uint32_t root_offset =
      flatbuffers::ReadScalar<flatbuffers::uoffset_t>(flat_tensor_data->data());
  // The root table is at buf + root_offset. It must not point into the header
  // and must leave room for at least a vtable offset (soffset_t) at its
  // position.
  ET_CHECK_OR_RETURN_ERROR(
      root_offset >= kMinBufferSize &&
          root_offset <=
              flat_tensor_data->size() - sizeof(flatbuffers::soffset_t),
      InvalidExternalData,
      "FlatTensor root table offset %" PRIu32 " is invalid for data size %zu",
      root_offset,
      flat_tensor_data->size());

  // Get pointer to root of flatbuffer table.
  const flat_tensor_flatbuffer::FlatTensor* flat_tensor =
      flat_tensor_flatbuffer::GetFlatTensor(flat_tensor_data->data());

  // The file identifier above ("FT01") is bumped by convention only on a
  // backward-incompatible schema change, so it selects a schema family. The
  // version is the finer gate within that family: a file written by a newer
  // exporter is refused here instead of being misread field by field. Older
  // files stay loadable because the schema only grows by appending optional
  // fields.
  ET_CHECK_OR_RETURN_ERROR(
      flat_tensor->version() <= kMaxSupportedSchemaVersion,
      InvalidExternalData,
      "FlatTensor schema version %" PRIu32
      " is newer than the highest this runtime supports (%" PRIu32
      "). Export the data with an older ExecuTorch, or update the runtime.",
      flat_tensor->version(),
      kMaxSupportedSchemaVersion);

  // Validate flat_tensor.
  const auto* named_data = flat_tensor->named_data();
  ET_CHECK_OR_RETURN_ERROR(
      named_data != nullptr,
      InvalidExternalData,
      "FlatTensor named_data is nullptr, malformed PTD file.");
  for (flatbuffers::uoffset_t i = 0; i < named_data->size(); ++i) {
    ET_CHECK_OR_RETURN_ERROR(
        named_data->Get(i)->key() != nullptr,
        InvalidExternalData,
        "Named data key at index %" PRIu32 " is null. Malformed PTD file.",
        i);
  }

  ET_CHECK_OR_RETURN_ERROR(
      flat_tensor->segments() != nullptr,
      InvalidExternalData,
      "FlatTensor segments is nullptr, malformed PTD file.");

  return FlatTensorDataMap(
      fh.get(), std::move(flat_tensor_data.get()), flat_tensor, loader);
}

} // namespace extension
} // namespace executorch
